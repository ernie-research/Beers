import torch
import math


def compute_dynamic_noise_scale(
    image_seq_lens: torch.Tensor,
    ref_token_count: int = 256,
    base_scale: float = 1.0,
) -> torch.Tensor:
    """返回 [num_images] 的 σ_R 缩放因子."""
    return (base_scale * (image_seq_lens.float() / ref_token_count).sqrt()).clamp(max=4.0)


class SchedulerConfig:
    """
    scheduler configuration class
    """

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def get(self, key, default=None):
        """
        get method
        """
        return self.__dict__.get(key, default)

    def __getattr__(self, name):
        return self.__dict__.get(name)


class FlowMatchScheduler:
    """
    FlowMatchScheduler for flow-matching / rectified-flow training and inference.

    Timestep sampling modes (controlled by `timestep_sampling`):
        - "uniform"           : t ~ Uniform(sigma_min, sigma_max)  (vanilla)
        - "shift_uniform"     : shifted-uniform with alpha=shift
                                density  p(t) ∝ alpha / (alpha + (1-alpha)*t)^2
                                inverse-CDF: t = alpha*u / (1 + (alpha-1)*(1-u))
        - "shift_logit_norm"  : JiT 对齐的 logit-normal，参数写死 mu=0.8, sigma=0.8
                                sample: t = 1 - sigmoid(-0.8 + 0.8*eps),  eps~N(0,1)
                                (等价于 sigmoid(0.8 - 0.8*eps)，不读 shift/logit_norm_sigma)

    `shift` (alpha) is set directly in the yaml config, typically chosen to match
    the target training resolution.

    Loss reweighting (BSMNTW bell-curve weights) is controlled by `use_loss_reweight`.
    Set to False to use constant weight=1.
    """

    def __init__(
        self,
        num_inference_steps=100,
        num_train_timesteps=1000,
        shift=3.0,
        sigma_max=1.0,
        sigma_min=0.003 / 1.002,
        inverse_timesteps=False,
        extra_one_step=False,
        reverse_sigmas=False,
        # --- legacy exponential-shift (Flux) ---
        exponential_shift=False,
        exponential_shift_mu=None,
        shift_terminal=None,
        # --- timestep sampling mode ---
        timestep_sampling="uniform",   # "uniform" | "shift_uniform" | "shift_logit_norm"
        logit_norm_sigma=1.0,          # sigma for shift_logit_norm mode
        # --- loss reweight switch ---
        use_loss_reweight=True,
        # --- dynamic noise scale ---
        use_dynamic_noise_scale=False,
        dynamic_noise_ref_tokens=256,
        dynamic_noise_base_scale=1.0,
        # --- optional low-frequency attenuation before diffusion noise ---
        low_freq_dropout_prob=0.0,
        low_freq_sigma_min=0.75,
        low_freq_radius_max=0.15,
        low_freq_attenuation_min=0.5,
        low_freq_attenuation_max=0.95,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.exponential_shift = exponential_shift
        self.exponential_shift_mu = exponential_shift_mu
        self.shift_terminal = shift_terminal
        self.timestep_sampling = timestep_sampling
        self.logit_norm_sigma = logit_norm_sigma
        self.use_loss_reweight = use_loss_reweight
        self.use_dynamic_noise_scale = use_dynamic_noise_scale
        self.dynamic_noise_ref_tokens = dynamic_noise_ref_tokens
        self.dynamic_noise_base_scale = dynamic_noise_base_scale
        self.low_freq_dropout_prob = low_freq_dropout_prob
        self.low_freq_sigma_min = low_freq_sigma_min
        self.low_freq_radius_max = low_freq_radius_max
        self.low_freq_attenuation_min = low_freq_attenuation_min
        self.low_freq_attenuation_max = low_freq_attenuation_max

        if not 0.0 <= low_freq_dropout_prob <= 1.0:
            raise ValueError("low_freq_dropout_prob must be in [0, 1]")
        if not 0.0 <= low_freq_sigma_min < 1.0:
            raise ValueError("low_freq_sigma_min must be in [0, 1)")
        if not 0.0 < low_freq_radius_max <= 1.0:
            raise ValueError("low_freq_radius_max must be in (0, 1]")
        if not 0.0 <= low_freq_attenuation_min <= low_freq_attenuation_max <= 1.0:
            raise ValueError("low-frequency attenuation must satisfy 0 <= min <= max <= 1")

        self.set_timesteps(num_inference_steps, training=True)
        self.config = SchedulerConfig(
            num_train_timesteps=num_train_timesteps,
            shift=shift,
        )

    # ------------------------------------------------------------------
    # set_timesteps  (inference / init)
    # ------------------------------------------------------------------

    def set_timesteps(
        self,
        num_inference_steps=100,
        denoising_strength=1.0,
        training=False,
        shift=None,
        dynamic_shift_len=None,
        exponential_shift_mu=None,
    ):
        """
        Build the sigma/timestep grid used for inference (and BSMNTW training weights).

        dynamic_shift_len: image token count; used only by the legacy
                           exponential_shift (Flux-style) branch.
        """
        if shift is not None:
            self.shift = shift

        sigma_start = (
            self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        )
        if self.extra_one_step:
            self.sigmas = torch.linspace(
                sigma_start, self.sigma_min, num_inference_steps + 1
            )[:-1]
        else:
            self.sigmas = torch.linspace(
                sigma_start, self.sigma_min, num_inference_steps
            )
        if self.inverse_timesteps:
            self.sigmas = torch.flip(self.sigmas, dims=[0])

        if self.exponential_shift:
            if exponential_shift_mu is not None:
                mu = exponential_shift_mu
            elif dynamic_shift_len is not None:
                mu = self.calculate_shift(dynamic_shift_len)
            else:
                mu = self.exponential_shift_mu
            self.sigmas = math.exp(mu) / (math.exp(mu) + (1 / self.sigmas - 1))
        else:
            self.sigmas = (
                self.shift * self.sigmas / (1 + (self.shift - 1) * self.sigmas)
            )

        if self.shift_terminal is not None:
            one_minus_z = 1 - self.sigmas
            scale_factor = one_minus_z[-1] / (1 - self.shift_terminal)
            self.sigmas = 1 - (one_minus_z / scale_factor)
        if self.reverse_sigmas:
            self.sigmas = 1 - self.sigmas

        self.timesteps = self.sigmas * self.num_train_timesteps

        if training and self.use_loss_reweight:
            x = self.timesteps
            y = torch.exp(
                -2 * ((x - num_inference_steps / 2) / num_inference_steps) ** 2
            )
            y_shifted = y - y.min()
            bsmntw_weighing = y_shifted * (num_inference_steps / y_shifted.sum())
            self.linear_timesteps_weights = bsmntw_weighing
        else:
            # constant weight = 1; kept as tensor so callers need not branch
            self.linear_timesteps_weights = torch.ones(len(self.timesteps))

        self.training = training

    # ------------------------------------------------------------------
    # training-time timestep sampling
    # ------------------------------------------------------------------

    def sample_timesteps(self, num_images, generator=None, device=None):
        """
        Sample one sigma per image for training.

        Modes (self.timestep_sampling):
          "uniform"
              t ~ Uniform on the pre-built discrete sigma grid (legacy).

          "shift_uniform"
              Shifted-uniform distribution with alpha = self.shift.
              Density:    p(t) ∝ alpha / (alpha + (1-alpha)*t)^2
              Inverse-CDF: t = alpha*u / (1 + (alpha-1)*(1-u)),  u~U(0,1)

          "shift_logit_norm"
              JiT 对齐的 logit-normal，参数写死 mu=0.8, sigma=0.8（不读 yaml 的
              shift / logit_norm_sigma）。
              Sample:  t = 1 - sigmoid(-0.8 + 0.8*eps) == sigmoid(0.8 - 0.8*eps),  eps~N(0,1)

        `alpha` = self.shift, set directly in yaml per training resolution.

        Returns:
            sigmas:    Tensor [num_images]
            timesteps: Tensor [num_images]  (= sigmas * num_train_timesteps)
        """
        dev = device if device is not None else "cpu"

        if self.timestep_sampling == "uniform":
            ids = torch.randint(
                0, len(self.timesteps),
                (num_images,),
                generator=generator,
                device=dev,
            )
            sigmas = self.sigmas.to(dev)[ids]
            return sigmas, sigmas * self.num_train_timesteps

        alpha = self.shift
        u = torch.rand(num_images, generator=generator, device=dev)  # U(0,1)

        if self.timestep_sampling == "shift_uniform":
            # inverse-CDF of  p(t) ∝ alpha / (alpha + (1-alpha)*t)^2
            sigmas = alpha * u / (1.0 + (alpha - 1.0) * (1.0 - u))

        elif self.timestep_sampling == "shift_logit_norm":
            # JiT 对齐：写死 logit-normal (mu=0.8, sigma=0.8)，不使用 yaml 的 shift/logit_norm_sigma。
            # 1 - sigmoid(-0.8 + 0.8*eps) == sigmoid(0.8 - 0.8*eps)，中位 sigma≈0.69，噪声整体偏高。
            eps = torch.randn(num_images, generator=generator, device=dev)
            sigmas = 1 - torch.sigmoid(-0.8 + 0.8 * eps)

        else:
            raise ValueError(
                f"Unknown timestep_sampling='{self.timestep_sampling}'. "
                "Choose from: 'uniform', 'shift_uniform', 'shift_logit_norm'."
            )

        sigmas = sigmas.clamp(self.sigma_min, self.sigma_max)
        timesteps = sigmas * self.num_train_timesteps
        return sigmas, timesteps

    # ------------------------------------------------------------------
    # inference step
    # ------------------------------------------------------------------

    def step(self, model_output, timestep, sample, to_final=False, predict_x0=False, **kwargs):
        """
        step function for sampling
        """
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        if to_final or timestep_id + 1 >= len(self.timesteps):
            sigma_ = 1 if (self.inverse_timesteps or self.reverse_sigmas) else 0
        else:
            sigma_ = self.sigmas[timestep_id + 1]
        if predict_x0:
            model_output = (sample - model_output) / sigma.clamp(min=0.05)
        prev_sample = sample + model_output * (sigma_ - sigma)
        return prev_sample

    # ------------------------------------------------------------------
    # noise addition
    # ------------------------------------------------------------------

    def add_noise_batch_packing(self, original_samples, noise, timesteps):
        """
        Per token add noise for flattened packed sequences.

        Args:
            original_samples: [Total_Tokens, C]
            noise:            [Total_Tokens, C]
            timesteps:        [Total_Tokens] (aligned 1:1 with samples)
        """
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor(timesteps, device=original_samples.device)

        timesteps = timesteps.to(self.timesteps.device)
        dist = (timesteps.unsqueeze(1) - self.timesteps.unsqueeze(0)).abs()
        idx = dist.argmin(dim=1)
        sigmas = self.sigmas[idx].to(original_samples.device)
        sigmas = sigmas.unsqueeze(-1)
        sample = (1 - sigmas) * original_samples + sigmas * noise
        return sample

    def add_noise_batch_packing_direct(self, original_samples, noise, sigmas):
        """
        Add noise using pre-computed sigma values (no grid lookup).
        Used when timesteps are sampled continuously (shift_uniform / shift_logit_norm).

        Args:
            original_samples: [Total_Tokens, C]
            noise:            [Total_Tokens, C]
            sigmas:           [Total_Tokens] or [Total_Tokens, 1]
        """
        if sigmas.ndim == 1:
            sigmas = sigmas.unsqueeze(-1)
        sigmas = sigmas.to(original_samples.device)
        return (1 - sigmas) * original_samples + sigmas * noise

    # ------------------------------------------------------------------
    # sigma lookup helpers
    # ------------------------------------------------------------------

    def get_sigmas_batch_packing(self, timesteps, device):
        """
        Get sigma values for packing mode timesteps.
        timesteps: [Total_Tokens] - per-token timesteps
        Returns: [Total_Tokens, 1] sigmas for broadcasting with [Total_Tokens, C] tensors
        """
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor(timesteps, device=self.timesteps.device)
        else:
            timesteps = timesteps.to(self.timesteps.device)

        dist = (timesteps.unsqueeze(1) - self.timesteps.unsqueeze(0)).abs()
        idx = dist.argmin(dim=1)
        sigmas = self.sigmas[idx].to(device)
        return sigmas.unsqueeze(-1)

    # ------------------------------------------------------------------
    # loss reweighting
    # ------------------------------------------------------------------

    def training_weight(self, timestep):
        """
        Training reweight function (batch mode, [B] timesteps).
        Returns constant 1 when use_loss_reweight=False.
        """
        timestep = timestep.to(self.timesteps.device)
        dist = (self.timesteps[None, :] - timestep[:, None]).abs()
        timestep_id = dist.argmin(dim=1)  # [B]
        weights = self.linear_timesteps_weights[timestep_id]  # [B]
        return weights

    def training_weight_packing(self, timestep):
        """
        Training reweight function for flattened packed sequences.

        Args:
            timestep: Tensor of shape [Total_Tokens].

        Returns:
            weights: Tensor of shape [Total_Tokens].
            Returns constant 1 when use_loss_reweight=False.
        """
        if not torch.is_tensor(timestep):
            timestep = torch.tensor(timestep, device=self.timesteps.device)
        else:
            timestep = timestep.to(self.timesteps.device)
        dist = (timestep.unsqueeze(1) - self.timesteps.unsqueeze(0)).abs()
        timestep_id = dist.argmin(dim=1)
        weights = self.linear_timesteps_weights[timestep_id]  # [Total_Tokens]
        return weights

    # ------------------------------------------------------------------
    # legacy helpers
    # ------------------------------------------------------------------

    def calculate_shift(
        self,
        image_seq_len,
        base_seq_len=256,
        max_seq_len=8192,
        base_shift=0.5,
        max_shift=0.9,
    ):
        """
        Compute mu for exponential-shift (Flux-style) from sequence length.
        """
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        mu = image_seq_len * m + b
        return mu
