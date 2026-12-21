use gedk::prelude::*;

/// Minimal headless-safe GEDK view reporting active `vqf` filter configuration.
pub struct VqfView {
    pub backend: &'static str,
    pub variant: &'static str,
    pub precision: &'static str,
    pub sample_rate_hz: f64,
    pub tau_acc: f64,
    pub tau_mag: f64,
    pub motion_bias_est: bool,
    pub rest_bias_est: bool,
    pub mag_dist_rejection: bool,
}

impl Default for VqfView {
    fn default() -> Self {
        Self {
            backend: "rust",
            variant: "vqf",
            precision: "f64",
            sample_rate_hz: 100.0,
            tau_acc: 3.0,
            tau_mag: 9.0,
            motion_bias_est: true,
            rest_bias_est: true,
            mag_dist_rejection: true,
        }
    }
}

impl Render for VqfView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "vqf [{}] variant={} {} fs={:.1}Hz tauAcc={:.2} tauMag={:.2} motion={} rest={} magRej={}",
            self.backend,
            self.variant,
            self.precision,
            self.sample_rate_hz,
            self.tau_acc,
            self.tau_mag,
            self.motion_bias_est,
            self.rest_bias_est,
            self.mag_dist_rejection,
        ))
    }
}
