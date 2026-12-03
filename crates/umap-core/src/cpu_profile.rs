//! The instruction set umap-learn's Numba kernels are compiled for.
//!
//! Numba compiles for the host CPU and its features. `NUMBA_CPU_NAME` names
//! another CPU, but only `generic` also drops the features; any other name
//! keeps the host's features unless `NUMBA_CPU_FEATURES` lists them (as
//! `+feature` / `-feature` over the named CPU's defaults). The features decide
//! whether `fastmath` kernels fuse multiply-adds (FMA) and how wide their
//! vectors are, which changes their rounding. Bitwise parity is verified for
//! x86-64 with AVX2 and FMA (no AVX-512) and, by emulation, for baseline
//! x86-64 without AVX. The other profiles are unverified.

use std::sync::OnceLock;

/// The instruction-set profile of umap-learn's compiled kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuProfile {
    /// x86-64 with AVX2 and FMA, without AVX-512 (the verified profile).
    Avx2Fma,
    /// x86-64 with AVX-512 (unverified: wider vectors are possible).
    Avx512,
    /// x86-64 with AVX but no FMA (unverified).
    AvxNoFma,
    /// x86-64 without AVX (SSE only), as `NUMBA_CPU_NAME=generic` compiles.
    Generic,
    /// Another architecture or feature mix (unverified).
    Other,
}

impl CpuProfile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Avx2Fma => "x86-64 AVX2+FMA",
            Self::Avx512 => "x86-64 AVX-512",
            Self::AvxNoFma => "x86-64 AVX without FMA",
            Self::Generic => "x86-64 without AVX (SSE)",
            Self::Other => "other instruction set",
        }
    }

    /// Whether bitwise parity with umap-learn has been verified (baseline
    /// x86-64 only by emulation with `NUMBA_CPU_NAME=generic`).
    pub fn verified(self) -> bool {
        matches!(self, Self::Avx2Fma | Self::Generic)
    }

    /// Whether the Numba kernels fuse multiply-adds.
    pub fn fused(self) -> bool {
        matches!(self, Self::Avx2Fma | Self::Avx512 | Self::Other)
    }
}

/// The instruction-set extensions that decide a profile.
#[derive(Clone, Copy, Default)]
struct Features {
    avx: bool,
    avx2: bool,
    fma: bool,
    avx512f: bool,
}

impl Features {
    fn profile(self) -> CpuProfile {
        if self.avx512f {
            CpuProfile::Avx512
        } else if self.avx2 && self.fma {
            CpuProfile::Avx2Fma
        } else if self.avx && !self.fma {
            CpuProfile::AvxNoFma
        } else if !self.avx {
            CpuProfile::Generic
        } else {
            // AVX with FMA but not AVX2 (for example, AMD Piledriver).
            CpuProfile::Other
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn host() -> Self {
        Self {
            avx: std::is_x86_feature_detected!("avx"),
            avx2: std::is_x86_feature_detected!("avx2"),
            fma: std::is_x86_feature_detected!("fma"),
            avx512f: std::is_x86_feature_detected!("avx512f"),
        }
    }

    /// LLVM's defaults for a CPU name (only the families that matter here).
    fn of_cpu(name: &str) -> Option<Self> {
        let all = |avx512f| Self {
            avx: true,
            avx2: true,
            fma: true,
            avx512f,
        };
        Some(match name {
            "generic" | "x86-64" | "core2" | "nehalem" | "westmere" | "x86-64-v2" => {
                Self::default()
            }
            "sandybridge" | "ivybridge" | "btver2" => Self {
                avx: true,
                ..Self::default()
            },
            "haswell" | "broadwell" | "skylake" | "alderlake" | "raptorlake" | "meteorlake"
            | "znver1" | "znver2" | "znver3" | "x86-64-v3" => all(false),
            "skylake-avx512" | "cascadelake" | "cooperlake" | "cannonlake" | "icelake-client"
            | "icelake-server" | "tigerlake" | "sapphirerapids" | "rocketlake" | "znver4"
            | "znver5" | "x86-64-v4" => all(true),
            _ => return None,
        })
    }

    /// Apply an LLVM feature string such as `+avx,-fma`.
    fn with(mut self, list: &str) -> Self {
        for item in list.split(',').map(str::trim) {
            let (on, name) = match item.split_at_checked(1) {
                Some(("+", name)) => (true, name),
                Some(("-", name)) => (false, name),
                _ => continue,
            };
            match name {
                "avx" => self.avx = on,
                "avx2" => self.avx2 = on,
                "fma" => self.fma = on,
                "avx512f" => self.avx512f = on,
                _ => {}
            }
        }
        self
    }
}

fn detect() -> CpuProfile {
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuProfile::Other
    }
    #[cfg(target_arch = "x86_64")]
    {
        let read = |key| {
            std::env::var(key)
                .ok()
                .filter(|value: &String| !value.is_empty())
        };
        let name = read("NUMBA_CPU_NAME");
        let features = read("NUMBA_CPU_FEATURES");
        let generic = name
            .as_deref()
            .is_some_and(|name| name.eq_ignore_ascii_case("generic"));
        match (features, generic) {
            // Numba gives `generic` no features unless they are listed.
            (None, true) => CpuProfile::Generic,
            // Any other name keeps the host's features.
            (None, false) => Features::host().profile(),
            (Some(list), _) => {
                let base = match name.as_deref() {
                    None => Some(Features::host()),
                    Some(name) => Features::of_cpu(&name.to_ascii_lowercase()),
                };
                match base {
                    Some(base) => base.with(&list).profile(),
                    None => CpuProfile::Other,
                }
            }
        }
    }
}

/// The profile for this process, read once.
pub fn cpu_profile() -> CpuProfile {
    static PROFILE: OnceLock<CpuProfile> = OnceLock::new();
    *PROFILE.get_or_init(detect)
}

/// CPUs whose LLVM tuning treats vector square roots as slow, among those
/// checked: `fastmath` kernels then estimate vectorized float32 roots
/// (`rsqrtps` and one refinement). Skylake, Zen 1 and Zen 3 take them exactly.
const ESTIMATED_SQRT_CPUS: &[&str] = &["sandybridge", "ivybridge", "haswell", "broadwell"];

/// Whether umap-learn's kernels estimate vectorized float32 square roots,
/// read once. Numba tunes for `NUMBA_CPU_NAME` when it is set, else for the
/// host, identified here by its CPUID family and model (unverified on such a
/// host). Only the AVX profiles vectorize the roots in question.
pub fn estimated_vector_sqrt() -> bool {
    static ESTIMATED: OnceLock<bool> = OnceLock::new();
    *ESTIMATED.get_or_init(|| {
        if !matches!(cpu_profile(), CpuProfile::Avx2Fma | CpuProfile::AvxNoFma) {
            return false;
        }
        match std::env::var("NUMBA_CPU_NAME")
            .ok()
            .filter(|name| !name.is_empty())
        {
            Some(name) => ESTIMATED_SQRT_CPUS.contains(&name.to_ascii_lowercase().as_str()),
            None => host_estimates_sqrt(),
        }
    })
}

#[cfg(target_arch = "x86_64")]
fn host_estimates_sqrt() -> bool {
    use std::arch::x86_64::__cpuid;
    // SAFETY: every x86-64 CPU implements CPUID leaves 0 and 1.
    let (vendor, signature) = unsafe { (__cpuid(0), __cpuid(1).eax) };
    let intel = [vendor.ebx, vendor.edx, vendor.ecx]
        == [b"Genu", b"ineI", b"ntel"].map(|word| u32::from_le_bytes(*word));
    let family = (signature >> 8) & 0xF;
    if !intel || family != 6 {
        // Other AVX-only CPUs keep the Sandy Bridge estimate (unverified).
        return cpu_profile() == CpuProfile::AvxNoFma;
    }
    let model = ((signature >> 4) & 0xF) | (((signature >> 16) & 0xF) << 4);
    // Sandy Bridge, Ivy Bridge, Haswell and Broadwell, as LLVM names hosts.
    matches!(
        model,
        0x2A | 0x2D | 0x3A | 0x3E | 0x3C | 0x3F | 0x45 | 0x46 | 0x3D | 0x47 | 0x4F | 0x56
    )
}

#[cfg(not(target_arch = "x86_64"))]
fn host_estimates_sqrt() -> bool {
    false
}

/// A float32 reduction as baseline x86-64 kernels group it: two 4-lane
/// accumulators over blocks of eight (`start` in the first lane), their
/// lane sums reduced as `(v0 + v2) + (v1 + v3)`, then one at a time.
#[inline(always)]
pub(crate) fn narrow_reduction(width: usize, start: f32, step: impl Fn(usize, f32) -> f32) -> f32 {
    let block_end = width / 8 * 8;
    let mut sum = start;
    if block_end != 0 {
        let (mut low, mut high) = ([0.0_f32; 4], [0.0_f32; 4]);
        low[0] = sum;
        for i in (0..block_end).step_by(8) {
            for (lane, (low, high)) in low.iter_mut().zip(high.iter_mut()).enumerate() {
                *low = step(i + lane, *low);
                *high = step(i + 4 + lane, *high);
            }
        }
        let v: [f32; 4] = std::array::from_fn(|lane| low[lane] + high[lane]);
        sum = (v[0] + v[2]) + (v[1] + v[3]);
    }
    for i in block_end..width {
        sum = step(i, sum);
    }
    sum
}

/// A float64 sum as baseline x86-64 kernels group it: two 2-lane
/// accumulators over blocks of four, added lane by lane and then across the
/// two lanes, followed by the remaining terms one at a time.
#[inline(always)]
pub(crate) fn narrow_f64_sum(width: usize, term: impl Fn(usize) -> f64) -> f64 {
    let block_end = width / 4 * 4;
    let mut sum = 0.0;
    if block_end != 0 {
        let (mut low, mut high) = ([0.0_f64; 2], [0.0_f64; 2]);
        for i in (0..block_end).step_by(4) {
            for lane in 0..2 {
                low[lane] += term(i + lane);
                high[lane] += term(i + 2 + lane);
            }
        }
        sum = (low[0] + high[0]) + (low[1] + high[1]);
    }
    for i in block_end..width {
        sum += term(i);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::{CpuProfile, Features};

    #[test]
    fn feature_lists_override_the_named_cpu() {
        let sandybridge = Features::of_cpu("sandybridge").unwrap();
        assert_eq!(sandybridge.with("+avx").profile(), CpuProfile::AvxNoFma);
        assert_eq!(
            sandybridge.with("+avx2,+fma").profile(),
            CpuProfile::Avx2Fma
        );
        let raptorlake = Features::of_cpu("raptorlake").unwrap();
        assert_eq!(raptorlake.profile(), CpuProfile::Avx2Fma);
        assert_eq!(
            raptorlake.with("-fma,-avx2").profile(),
            CpuProfile::AvxNoFma
        );
        assert_eq!(
            raptorlake.with("-avx,-avx2,-fma").profile(),
            CpuProfile::Generic
        );
        assert_eq!(
            Features::of_cpu("generic").unwrap().profile(),
            CpuProfile::Generic
        );
        assert_eq!(
            Features::of_cpu("skylake-avx512").unwrap().profile(),
            CpuProfile::Avx512
        );
    }
}
