//! What the driver says of a lost device (VK_EXT_device_fault, on full_features devices that offer it).
use crate::Memory;
use ash::vk;

impl Memory {
    /// The driver's account of the device's loss: its description, the faulting addresses and its own
    /// codes. `None` without the extension or an account.
    pub fn device_fault(&self) -> Option<String> {
        let name = |c: Result<&std::ffi::CStr, _>| c.map(|c: &std::ffi::CStr| c.to_string_lossy().into_owned()).unwrap_or_default();
        // SAFETY: the instance and devices are this `Memory`'s, the extension is enabled where it is
        // offered (`new`), and the arrays hold the counts the first call returned.
        unsafe {
            let offered = self.cfg.full_features
                && self.instance.enumerate_device_extension_properties(self.pdev).is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::device_fault::NAME)));
            let mut f = vk::PhysicalDeviceFaultFeaturesEXT::default();
            self.instance.get_physical_device_features2(self.pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f));
            if !offered || f.device_fault != vk::TRUE {
                return None;
            }
            let get = ash::ext::device_fault::Device::new(&self.instance, &self.device).fp().get_device_fault_info_ext;
            let mut n = vk::DeviceFaultCountsEXT::default();
            if get(self.device.handle(), &mut n, std::ptr::null_mut()) != vk::Result::SUCCESS {
                return None;
            }
            n.vendor_binary_size = 0;
            let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); n.address_info_count as usize];
            let mut codes = vec![vk::DeviceFaultVendorInfoEXT::default(); n.vendor_info_count as usize];
            let mut info = vk::DeviceFaultInfoEXT::default();
            (info.p_address_infos, info.p_vendor_infos) = (addrs.as_mut_ptr(), codes.as_mut_ptr());
            if !matches!(get(self.device.handle(), &mut n, &mut info), vk::Result::SUCCESS | vk::Result::INCOMPLETE) {
                return None;
            }
            let addrs: Vec<String> = addrs[..n.address_info_count as usize].iter().map(|a| format!("{:?} {:#x} (+-{:#x})", a.address_type, a.reported_address, a.address_precision)).collect();
            let codes: Vec<String> = codes[..n.vendor_info_count as usize].iter().map(|c| format!("{} {:#x} {:#x}", name(c.description_as_c_str()), c.vendor_fault_code, c.vendor_fault_data)).collect();
            let what = name(info.description_as_c_str());
            (!what.is_empty() || !addrs.is_empty() || !codes.is_empty()).then(|| format!("{what}; addresses [{}]; driver codes [{}]", addrs.join(", "), codes.join(", ")))
        }
    }
}
