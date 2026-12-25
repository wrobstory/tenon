//! Native Apple Silicon Metal GPU backend implementing `tenon_core::ComputeBackend`.
//!
//! Upgrades incorporated from multi-model reviews:
//! - Lockstep 1-SIMD-group (32-lane) kernels with ZERO threadgroup memory and ZERO barriers
//! - Separate specialized 3-DOF (`refine_icp_sym`) and 6-DOF (`refine_icp_free`) pipelines
//! - Single 16-byte packed surface-site load + 16-byte packed skin points (2x less bandwidth)
//! - Safe math mode (`MTLMathMode::Safe`), verified `threadExecutionWidth == 32`,
//!   `MTLCommandBuffer::status()` error checks, unique `atlas.uid()` cache key, and
//!   reusable grow-only shared scratch buffers (zero per-query buffer allocations on warm calls).

#[cfg(target_vendor = "apple")]
mod apple {
    use anyhow::{Context, Result, anyhow, bail};
    use tenon_atlas::Atlas;
    use tenon_core::{
        CoarsePoseTask, ComputeBackend, PreparedSurface, RefineResult, RefineTask, SurfaceGrid,
    };
    use bytemuck::{Pod, Zeroable, cast_slice};
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLMathMode, MTLResourceOptions,
        MTLSize,
    };
    use std::any::Any;
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::Mutex;

    const SHADER_SRC: &str = include_str!("kernels.metal");

    #[derive(Clone, Copy, Pod, Zeroable)]
    #[repr(C)]
    struct SurfaceParams {
        origin_inv_cell: [f32; 4],
        dims: [u32; 4],
    }

    // Tightly scoped wrapper solely for Apple Metal thread-safe handles
    // (MTLDevice, MTLCommandQueue, MTLComputePipelineState, StorageModeShared MTLBuffer).
    struct MetalHandle<T>(T);
    unsafe impl<T> Send for MetalHandle<T> {}
    unsafe impl<T> Sync for MetalHandle<T> {}

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;

    struct CachedAtlasBuffers {
        atlas_uid: u64,
        coarse: MtlBuf,
        fine: MtlBuf,
    }

    #[derive(Default)]
    struct ScratchBuffers {
        coarse_tasks: Option<(usize, MtlBuf)>,
        coarse_out: Option<(usize, MtlBuf)>,
        refine_tasks: Option<(usize, MtlBuf)>,
        refine_out: Option<(usize, MtlBuf)>,
    }

    struct MetalPreparedSurface {
        grid: SurfaceGrid,
        params: SurfaceParams,
        grid_idx_buf: MetalHandle<MtlBuf>,
        sites_buf: MetalHandle<MtlBuf>,
    }

    impl PreparedSurface for MetalPreparedSurface {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn grid(&self) -> &SurfaceGrid {
            &self.grid
        }
    }

    /// Native Apple Silicon Metal GPU compute backend.
    pub struct MetalBackend {
        device: MetalHandle<Retained<ProtocolObject<dyn MTLDevice>>>,
        queue: MetalHandle<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
        coarse_pso: MetalHandle<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        refine_sym_pso: MetalHandle<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        refine_free_pso: MetalHandle<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        atlas_cache: Mutex<Option<MetalHandle<CachedAtlasBuffers>>>,
        scratch: Mutex<MetalHandle<ScratchBuffers>>,
        device_name: String,
    }

    impl MetalBackend {
        pub fn new() -> Result<Self> {
            let device =
                MTLCreateSystemDefaultDevice().context("no Metal GPU device available")?;
            let device_name = device.name().to_string();
            let queue = device
                .newCommandQueue()
                .context("failed to create MTLCommandQueue")?;

            let opts = MTLCompileOptions::new();
            // Safe math preserves `isfinite` guards and guarantees exact IEEE/rint parity with CPU
            opts.setMathMode(MTLMathMode::Safe);

            let src = NSString::from_str(SHADER_SRC);
            let library = device
                .newLibraryWithSource_options_error(&src, Some(&opts))
                .map_err(|e| anyhow!("Metal shader compile failed: {}", e.localizedDescription()))?;

            let make_pso = |name: &str| -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
                let func = library
                    .newFunctionWithName(&NSString::from_str(name))
                    .with_context(|| format!("missing Metal function {name}"))?;
                let pso = device
                    .newComputePipelineStateWithFunction_error(&func)
                    .map_err(|e| anyhow!("{name} PSO failed: {}", e.localizedDescription()))?;
                // Verify 32-wide SIMD group assumption (prevents silent corruption on Intel/AMD GPUs!)
                let width = pso.threadExecutionWidth();
                let max_tg = pso.maxTotalThreadsPerThreadgroup();
                if width != 32 || max_tg < 32 {
                    bail!(
                        "Metal pipeline {name} requires SIMD width 32 (device `{device_name}` reported width={width}, max_tg={max_tg}); falling back to CPU"
                    );
                }
                Ok(pso)
            };

            let coarse_pso = make_pso("coarse_screen")?;
            let refine_sym_pso = make_pso("refine_icp_sym")?;
            let refine_free_pso = make_pso("refine_icp_free")?;

            Ok(Self {
                device: MetalHandle(device),
                queue: MetalHandle(queue),
                coarse_pso: MetalHandle(coarse_pso),
                refine_sym_pso: MetalHandle(refine_sym_pso),
                refine_free_pso: MetalHandle(refine_free_pso),
                atlas_cache: Mutex::new(None),
                scratch: Mutex::new(MetalHandle(ScratchBuffers::default())),
                device_name,
            })
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        fn upload_slice<T: Pod>(&self, slice: &[T]) -> Result<MtlBuf> {
            let bytes: &[u8] = cast_slice(slice);
            if bytes.is_empty() {
                return self
                    .device
                    .0
                    .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
                    .context("Metal empty buffer alloc failed");
            }
            let ptr = NonNull::new(bytes.as_ptr() as *mut c_void).context("null slice ptr")?;
            unsafe {
                self.device
                    .0
                    .newBufferWithBytes_length_options(
                        ptr,
                        bytes.len(),
                        MTLResourceOptions::StorageModeShared,
                    )
                    .context("Metal buffer upload failed")
            }
        }

        fn ensure_scratch(&self, slot: &mut Option<(usize, MtlBuf)>, min_bytes: usize) -> Result<MtlBuf> {
            let need = min_bytes.max(64);
            if let Some((cap, buf)) = slot.as_ref() {
                if *cap >= need {
                    return Ok(buf.clone());
                }
            }
            let cap = need.next_power_of_two();
            let buf = self
                .device
                .0
                .newBufferWithLength_options(cap, MTLResourceOptions::StorageModeShared)
                .context("Metal scratch buffer alloc failed")?;
            *slot = Some((cap, buf.clone()));
            Ok(buf)
        }

        fn get_or_upload_atlas(&self, atlas: &Atlas) -> Result<(MtlBuf, MtlBuf)> {
            let uid = atlas.uid();
            let mut guard = self.atlas_cache.lock().unwrap();
            if let Some(cached) = guard.as_ref() {
                if cached.0.atlas_uid == uid {
                    return Ok((cached.0.coarse.clone(), cached.0.fine.clone()));
                }
            }
            let coarse = self.upload_slice(atlas.coarse_points())?;
            let fine = self.upload_slice(atlas.fine_points())?;
            *guard = Some(MetalHandle(CachedAtlasBuffers {
                atlas_uid: uid,
                coarse: coarse.clone(),
                fine: fine.clone(),
            }));
            Ok((coarse, fine))
        }
    }

    fn check_cmd_status(cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>, label: &str) -> Result<()> {
        let status = cmd_buf.status();
        if status != MTLCommandBufferStatus::Completed {
            let detail = cmd_buf
                .error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_else(|| format!("status={status:?}"));
            bail!("Metal {label} command buffer failed: {detail}");
        }
        Ok(())
    }

    impl ComputeBackend for MetalBackend {
        fn name(&self) -> &'static str {
            "metal-gpu"
        }

        fn prepare_surface(
            &self,
            points: &[[f32; 3]],
            normals: &[[f32; 3]],
            cell: f32,
            pad: f32,
        ) -> Result<Box<dyn PreparedSurface>> {
            let grid = SurfaceGrid::try_build(points, normals, cell, pad)?;
            let params = SurfaceParams {
                origin_inv_cell: [grid.origin[0], grid.origin[1], grid.origin[2], grid.inv_cell],
                dims: [grid.dims[0], grid.dims[1], grid.dims[2], grid.sites.len() as u32],
            };
            let grid_idx_buf = MetalHandle(self.upload_slice(&grid.indices)?);
            let sites_buf = MetalHandle(self.upload_slice(&grid.sites)?);
            Ok(Box::new(MetalPreparedSurface {
                grid,
                params,
                grid_idx_buf,
                sites_buf,
            }))
        }

        fn score_coarse(
            &self,
            atlas: &Atlas,
            surface: &dyn PreparedSurface,
            tasks: &[CoarsePoseTask],
        ) -> Result<Vec<f32>> {
            if tasks.is_empty() {
                return Ok(Vec::new());
            }
            let surf = surface
                .as_any()
                .downcast_ref::<MetalPreparedSurface>()
                .context("surface was not prepared by MetalBackend")?;
            let (coarse_pts_buf, _) = self.get_or_upload_atlas(atlas)?;

            let mut scratch_guard = self.scratch.lock().unwrap();
            let tasks_bytes: &[u8] = cast_slice(tasks);
            let tasks_buf =
                self.ensure_scratch(&mut scratch_guard.0.coarse_tasks, tasks_bytes.len())?;
            let out_buf = self.ensure_scratch(
                &mut scratch_guard.0.coarse_out,
                tasks.len() * std::mem::size_of::<f32>(),
            )?;

            // Populate shared Metal buffer directly (zero new allocation on warm queries!)
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tasks_bytes.as_ptr(),
                    tasks_buf.contents().as_ptr() as *mut u8,
                    tasks_bytes.len(),
                );
            }

            let cmd_buf = self
                .queue
                .0
                .commandBuffer()
                .context("MTLCommandBuffer failed")?;
            let enc = cmd_buf
                .computeCommandEncoder()
                .context("MTLComputeCommandEncoder failed")?;
            enc.setComputePipelineState(&self.coarse_pso.0);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&coarse_pts_buf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&tasks_buf), 0, 1);
                let params_ptr =
                    NonNull::new(&surf.params as *const SurfaceParams as *mut c_void).unwrap();
                enc.setBytes_length_atIndex(params_ptr, std::mem::size_of::<SurfaceParams>(), 2);
                enc.setBuffer_offset_atIndex(Some(&surf.grid_idx_buf.0), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&surf.sites_buf.0), 0, 4);
                enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: tasks.len(),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_cmd_status(&cmd_buf, "coarse_screen")?;

            let scores = unsafe {
                std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const f32, tasks.len())
            };
            Ok(scores.to_vec())
        }

        fn refine_batch(
            &self,
            atlas: &Atlas,
            surface: &dyn PreparedSurface,
            tasks: &[RefineTask],
            symmetric: bool,
        ) -> Result<Vec<RefineResult>> {
            if tasks.is_empty() {
                return Ok(Vec::new());
            }
            let surf = surface
                .as_any()
                .downcast_ref::<MetalPreparedSurface>()
                .context("surface was not prepared by MetalBackend")?;
            let (_, fine_pts_buf) = self.get_or_upload_atlas(atlas)?;

            let mut scratch_guard = self.scratch.lock().unwrap();
            let tasks_bytes: &[u8] = cast_slice(tasks);
            let tasks_buf =
                self.ensure_scratch(&mut scratch_guard.0.refine_tasks, tasks_bytes.len())?;
            let out_buf = self.ensure_scratch(
                &mut scratch_guard.0.refine_out,
                tasks.len() * std::mem::size_of::<RefineResult>(),
            )?;

            unsafe {
                std::ptr::copy_nonoverlapping(
                    tasks_bytes.as_ptr(),
                    tasks_buf.contents().as_ptr() as *mut u8,
                    tasks_bytes.len(),
                );
            }

            let pso = if symmetric {
                &self.refine_sym_pso.0
            } else {
                &self.refine_free_pso.0
            };

            let cmd_buf = self
                .queue
                .0
                .commandBuffer()
                .context("MTLCommandBuffer failed")?;
            let enc = cmd_buf
                .computeCommandEncoder()
                .context("MTLComputeCommandEncoder failed")?;
            enc.setComputePipelineState(pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&fine_pts_buf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&tasks_buf), 0, 1);
                let params_ptr =
                    NonNull::new(&surf.params as *const SurfaceParams as *mut c_void).unwrap();
                enc.setBytes_length_atIndex(params_ptr, std::mem::size_of::<SurfaceParams>(), 2);
                enc.setBuffer_offset_atIndex(Some(&surf.grid_idx_buf.0), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&surf.sites_buf.0), 0, 4);
                enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: tasks.len(),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_cmd_status(&cmd_buf, if symmetric { "refine_icp_sym" } else { "refine_icp_free" })?;

            let results = unsafe {
                std::slice::from_raw_parts(
                    out_buf.contents().as_ptr() as *const RefineResult,
                    tasks.len(),
                )
            };
            Ok(results.to_vec())
        }
    }
}

#[cfg(target_vendor = "apple")]
pub use apple::MetalBackend;

#[cfg(not(target_vendor = "apple"))]
mod stub {
    use anyhow::{Result, bail};
    use tenon_atlas::Atlas;
    use tenon_core::{
        CoarsePoseTask, ComputeBackend, PreparedSurface, RefineResult, RefineTask,
    };

    pub struct MetalBackend;

    impl MetalBackend {
        pub fn new() -> Result<Self> {
            bail!("Metal backend is only available on Apple platforms")
        }

        pub fn device_name(&self) -> &str {
            "unavailable"
        }
    }

    impl ComputeBackend for MetalBackend {
        fn name(&self) -> &'static str {
            "metal-unavailable"
        }

        fn prepare_surface(
            &self,
            _: &[[f32; 3]],
            _: &[[f32; 3]],
            _: f32,
            _: f32,
        ) -> Result<Box<dyn PreparedSurface>> {
            bail!("Metal backend is only available on Apple platforms")
        }

        fn score_coarse(
            &self,
            _: &Atlas,
            _: &dyn PreparedSurface,
            _: &[CoarsePoseTask],
        ) -> Result<Vec<f32>> {
            bail!("Metal backend is only available on Apple platforms")
        }

        fn refine_batch(
            &self,
            _: &Atlas,
            _: &dyn PreparedSurface,
            _: &[RefineTask],
            _: bool,
        ) -> Result<Vec<RefineResult>> {
            bail!("Metal backend is only available on Apple platforms")
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
pub use stub::MetalBackend;
