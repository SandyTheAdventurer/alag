//! The addresses this machine can be reached at, for the share links printed
//! at startup.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, UdpSocket};

/// Every address another computer could use, each with its interface's name
/// (empty when unknown). The one internet traffic leaves from comes first.
/// Loopback, link-local and container bridges are left out, and IPv6 only
/// counts when the server listens on it.
pub fn addresses(ipv6: bool) -> Vec<(IpAddr, String)> {
    let mut found: Vec<(IpAddr, String)> = Vec::new();
    for (ip, name) in interfaces() {
        if usable(ip, &name, ipv6) && !found.iter().any(|(seen, _)| *seen == ip) {
            found.push((ip, name));
        }
    }
    if let Some(main) = default_route() {
        match found.iter().position(|(ip, _)| *ip == main) {
            Some(i) => {
                let first = found.remove(i);
                found.insert(0, first);
            }
            None if usable(main, "", ipv6) => found.insert(0, (main, String::new())),
            None => {}
        }
    }
    found
}

fn usable(ip: IpAddr, name: &str, ipv6: bool) -> bool {
    const BRIDGES: [&str; 6] = ["docker", "br-", "veth", "virbr", "podman", "cni"];
    if ip.is_loopback() || ip.is_unspecified() || BRIDGES.iter().any(|b| name.starts_with(b)) {
        return false;
    }
    match ip {
        IpAddr::V4(v4) => !v4.is_link_local(),
        // fe80::/10 needs a zone to be dialled, so it's no use in a link.
        IpAddr::V6(v6) => ipv6 && (v6.segments()[0] & 0xffc0) != 0xfe80,
    }
}

/// The address of the interface internet traffic would leave from. Connecting
/// a UDP socket sends nothing; it only picks the route.
fn default_route() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    Some(socket.local_addr().ok()?.ip())
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios"))]
fn interfaces() -> Vec<(IpAddr, String)> {
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

    // struct ifaddrs: the same field order on Linux and macOS. The sixth field is
    // a union on Linux and ifa_dstaddr on macOS; both are a pointer.
    #[repr(C)]
    struct IfAddrs {
        next: *mut IfAddrs,
        name: *const c_char,
        flags: c_uint,
        addr: *const u8,
        netmask: *const c_void,
        dstaddr: *const c_void,
        data: *mut c_void,
    }
    extern "C" {
        fn getifaddrs(list: *mut *mut IfAddrs) -> c_int;
        fn freeifaddrs(list: *mut IfAddrs);
    }
    const IFF_UP: c_uint = 0x1;
    const AF_INET: u8 = 2;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const AF_INET6: u8 = 10;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const AF_INET6: u8 = 30;

    let mut list: *mut IfAddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills `list` with a linked list it allocated, or fails.
    if unsafe { getifaddrs(&mut list) } != 0 {
        return Vec::new();
    }
    let mut found = Vec::new();
    let mut node = list;
    while !node.is_null() {
        // SAFETY: every node in the list is valid until freeifaddrs. A sockaddr
        // is at least as long as its family says: 16 bytes for IPv4, 28 for IPv6.
        unsafe {
            let entry = &*node;
            node = entry.next;
            if entry.addr.is_null() || entry.name.is_null() || entry.flags & IFF_UP == 0 {
                continue;
            }
            // Linux: a 16-bit family first. macOS: a length byte, then the family.
            #[cfg(any(target_os = "linux", target_os = "android"))]
            let family = u16::from_ne_bytes([*entry.addr, *entry.addr.add(1)]) as u8;
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let family = *entry.addr.add(1);
            let bytes = |at: usize, n: usize| std::slice::from_raw_parts(entry.addr.add(at), n);
            let ip = match family {
                AF_INET => {
                    let b = bytes(4, 4);
                    IpAddr::V4(Ipv4Addr::new(b[0], b[1], b[2], b[3]))
                }
                AF_INET6 => {
                    let mut b = [0u8; 16];
                    b.copy_from_slice(bytes(8, 16));
                    IpAddr::V6(Ipv6Addr::from(b))
                }
                _ => continue,
            };
            found.push((ip, CStr::from_ptr(entry.name).to_string_lossy().into_owned()));
        }
    }
    // SAFETY: `list` came from getifaddrs and is freed once.
    unsafe { freeifaddrs(list) };
    found
}

/// Listing interfaces elsewhere (Windows) needs a much larger system call, so
/// only the default route is shown there.
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios")))]
fn interfaces() -> Vec<(IpAddr, String)> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_addresses_nobody_else_can_dial() {
        assert!(!usable("127.0.0.1".parse().unwrap(), "lo", true));
        assert!(!usable("169.254.3.4".parse().unwrap(), "eth0", true));
        assert!(!usable("fe80::1".parse().unwrap(), "eth0", true));
        assert!(!usable("2001:db8::1".parse().unwrap(), "eth0", false));
        assert!(!usable("172.17.0.1".parse().unwrap(), "docker0", true));
        assert!(usable("192.168.1.20".parse().unwrap(), "wlan0", false));
        assert!(usable("2001:db8::1".parse().unwrap(), "eth0", true));
    }

    #[test]
    fn lists_this_machines_addresses_without_loopback() {
        let found = addresses(true);
        assert!(found.iter().all(|(ip, _)| !ip.is_loopback()));
        #[cfg(target_os = "linux")]
        assert!(interfaces().iter().any(|(ip, _)| ip.is_loopback()), "getifaddrs should see lo");
    }
}
