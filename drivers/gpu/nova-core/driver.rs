// SPDX-License-Identifier: GPL-2.0

use kernel::{
    auxiliary,
    device::Core,
    fwctl,
    io::resource,
    pci,
    pci::{
        Class,
        ClassMask,
        Vendor, //
    },
    prelude::*,
    sizes::SZ_16M,
    sync::atomic::{
        Atomic,
        Relaxed, //
    },
    types::ForLt,
};

use crate::{
    api::NovaCoreApi,
    fwctl::{
        NovaCoreFwCtl,
        NovaCoreFwCtlData, //
    },
    gpu::Gpu,
    vgpu::vgpu_api::NovaCoreVfApi, //
};

/// Counter for generating unique auxiliary device IDs.
static AUXILIARY_ID_COUNTER: Atomic<u32> = Atomic::new(0);

#[pin_data]
pub(crate) struct NovaCore<'bound> {
    #[allow(clippy::type_complexity)]
    #[uses('gpu: invariant)]
    _reg: auxiliary::Registration<'gpu, ForLt!(NovaCoreApi<'_>)>,
    /// Unregisters fwctl and drains its callbacks before GPU resources are dropped.
    #[uses('gpu: invariant)]
    _fwctl: fwctl::Registration<'gpu, NovaCoreFwCtl>,
    #[allow(clippy::type_complexity)]
    #[pin]
    #[uses('gpu: invariant)]
    _vf_registration: pci::VfRegistration<'gpu, ForLt!(NovaCoreVfApi<'_>)>,
    #[pin]
    #[uses('bar1)]
    pub(crate) gpu: Gpu<'bar>,
    bar: pci::Bar<'bound, BAR0_SIZE>,
    bar1: pci::Bar<'bound>,
}

pub(crate) struct NovaCoreDriver;

const BAR0_SIZE: usize = SZ_16M;

pub(crate) type Bar0<'a> = &'a pci::Bar<'a, BAR0_SIZE>;
pub(crate) type NovaRegisters = kernel::io::Region<BAR0_SIZE>;
pub(crate) type Bar1<'a> = &'a pci::Bar<'a>;

/// Logical PCI BAR of the GPU.
#[derive(Clone, Copy)]
#[repr(u32)]
pub(crate) enum GpuBar {
    /// MMIO register aperture (BAR0).
    Bar0 = 0,
    /// Virtual memory aperture for CPU/user access to GPU memory (BAR1).
    Bar1 = 1,
    /// Virtual memory aperture for driver-internal related usage (BAR2).
    Bar2 = 2,
}

impl GpuBar {
    /// Returns the Linux PCI resource index that holds this BAR.
    ///
    /// A 32-bit memory BAR occupies a single Linux PCI resource slot, while a 64-bit
    /// memory BAR consumes two consecutive slots (the first holds the full BAR and
    /// the second is empty), shifting the indices of subsequent BARs.
    ///
    /// Preceding BARs must be implemented and assigned so the `IORESOURCE_MEM_64`
    /// flags are valid and can be used to work out the width.
    pub(crate) fn resource_index(self, pdev: &pci::Device) -> Result<u32> {
        // CAST: `GpuBar` is backed by a `u32`.
        let steps = self as u32;

        let mut idx = 0u32;
        for _ in 0..steps {
            if pdev
                .resource_flags(idx)?
                .contains(resource::Flags::IORESOURCE_MEM_64)
            {
                idx += 2;
            } else {
                idx += 1;
            }
        }

        Ok(idx)
    }
}

kernel::pci_device_table!(
    PCI_TABLE,
    <NovaCoreDriver as pci::Driver>::IdInfo,
    [
        // Modern NVIDIA GPUs will show up as either VGA or 3D controllers.
        (
            pci::DeviceId::from_class_and_vendor(
                Class::DISPLAY_VGA,
                ClassMask::ClassSubclass,
                Vendor::NVIDIA
            ),
            ()
        ),
        (
            pci::DeviceId::from_class_and_vendor(
                Class::DISPLAY_3D,
                ClassMask::ClassSubclass,
                Vendor::NVIDIA
            ),
            ()
        ),
    ]
);

#[vtable]
impl pci::Driver for NovaCoreDriver {
    type IdInfo = ();
    type Data<'bound> = NovaCore<'bound>;
    const ID_TABLE: pci::IdTable<Self::IdInfo> = &PCI_TABLE;

    fn probe<'bound>(
        pdev: &'bound pci::Device<Core<'_>>,
        _info: Option<&'bound Self::IdInfo>,
    ) -> impl PinInit<Self::Data<'bound>, Error> + 'bound {
        dev_dbg!(pdev, "Probe Nova Core GPU driver.\n");

        try_pin_init!(NovaCore {
            _: {
                crate::NovaCoreModule::check_bind_allowed(pdev)?;
            },

            _: {
                if pdev.is_virtfn() {
                    return Err(ENODEV);
                }

                pdev.enable_device_mem()?;
                pdev.set_master();
            },

            bar: {
                let bar0_idx = GpuBar::Bar0.resource_index(pdev)?;
                pdev.iomap_region_sized::<BAR0_SIZE>(bar0_idx, c"nova-core/bar0")?
            },

            bar1: {
                let bar1_idx = GpuBar::Bar1.resource_index(pdev)?;
                pdev.iomap_region(bar1_idx, c"nova-core/bar1")?
            },

            // Run self-tests that do not depend on the `Gpu` instance.
            #[cfg(CONFIG_NOVA_CORE_SELFTESTS)]
            _: {
                let spec = crate::gpu::Spec::new(pdev.as_ref(), bar)?;

                // We must wait for GFW_BOOT completion before doing any significant setup on
                // the GPU.
                Gpu::wait_gfw_boot_completion(pdev.as_ref(), bar, spec.chipset)?;

                // The self-test disables and drains the whole tree, so it has to run before
                // `Gpu::new` boots the GSP.
                crate::irq::doorbell_test::run_selftest(pdev, bar, spec.chipset)?;
            },

            gpu <- Gpu::new(pdev, bar, bar1).pin_chain(|_gpu| {
                #[cfg(CONFIG_NOVA_CORE_SELFTESTS)]
                _gpu.run_selftests(pdev);
                Ok(())
            }),

            // SAFETY: The registration is stored in `NovaCore`, this driver's bus device
            // private data.
            _vf_registration <- unsafe {
                pci::VfRegistration::new(pdev, NovaCoreVfApi::new(pdev, gpu))
            },

            // SAFETY: `NovaCore` is dropped when the device is unbound; i.e. `mem::forget()` is
            // never called on it.
            _reg: unsafe {
                auxiliary::Registration::new_with_lt(
                    pdev.as_ref(),
                    c"nova-drm",
                    // TODO[XARR]: Use XArray or perhaps IDA for proper ID
                    // allocation/recycling. For now, use a simple atomic counter that
                    // never recycles IDs.
                    AUXILIARY_ID_COUNTER.fetch_add(1, Relaxed),
                    crate::MODULE_NAME,
                    NovaCoreApi::new(pdev, gpu),
                )?
            },

            _fwctl: {
                let fwctl_dev = fwctl::Device::<NovaCoreFwCtl>::new(pdev.as_ref())?;

                // SAFETY: The device is newly allocated, unregistered, and parented to `pdev`.
                // The self-referential borrow keeps `gpu` alive until fwctl is unregistered
                // and its callbacks are drained. `NovaCore` is dropped before `pdev` unbinds.
                unsafe {
                    fwctl::Registration::new(
                        pdev.as_ref(),
                        &fwctl_dev,
                        NovaCoreFwCtlData::new(gpu.get_ref().cmdq()),
                    )?
                }
            },
        })
    }

    fn sriov_enable<'a>(
        _dev: &'a pci::Device<Core<'_>>,
        this: Pin<&Self::Data<'a>>,
        token: pci::SriovEnable<'a>,
    ) -> Result<pci::SriovEnabled<'a>> {
        // Without vGPU mode, the firmware has not set up the VFs.
        if this.gpu().vgpu_manager().is_none() {
            return Err(ENODEV);
        }
        token.enable_all()
    }

    fn sriov_disable<'a>(
        _dev: &'a pci::Device<Core<'_>>,
        _this: Pin<&Self::Data<'a>>,
        token: pci::SriovDisable<'a>,
    ) -> Result {
        token.disable();
        Ok(())
    }
}
