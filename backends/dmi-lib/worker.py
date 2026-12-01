"""DMI's V1 vLLM worker attached to a layer range, the form DMI documents for a configuration with
`observations.layers` (docs/vllm.md, "Verifying the configurator runtime attach"): the worker's own
self-attach is suppressed around `super().load_model()`, then `dmi.configuration.attach_config`
installs the hooks named in `dmx_hook_selection` over the inclusive range `isb_dmi_layers`
([start, end], or none for every layer). vLLM loads this class in each worker process by its
qualified name, `backends.dmi-lib.worker.LayerRangeWorker` (PYTHONPATH holds the repository)."""
from dmi.configuration import DMIConfig, LayerSelection, ObservationConfig, attach_config
from dmi_vllm_integration.adapter import DMXGPUWorker

LAYERS_KEY = "isb_dmi_layers"


class LayerRangeWorker(DMXGPUWorker):
    def load_model(self, *args, **kwargs):
        adaptor, self.adaptor = self.adaptor, None      # suppress the worker's self-attach
        try:
            super().load_model(*args, **kwargs)
        finally:
            self.adaptor = adaptor
        if adaptor is None:
            return
        extra = self.vllm_config.additional_config
        bounds = extra.get(LAYERS_KEY)
        observations = ObservationConfig(
            hooks=[hook for hook in extra["dmx_hook_selection"].split(",") if hook],
            layers=None if bounds is None else LayerSelection(*bounds))
        attach_config(adaptor, self.model_runner.model, DMIConfig(observations=observations))

    def isb_set_capture(self, enabled: bool) -> None:
        """Turn DMI's capture on or off, the switch the worker itself flips around warm-up: off, a
        forward takes vLLM's plain step and the producers copy nothing."""
        self.adaptor.engine.set_capture_enabled(bool(enabled))
