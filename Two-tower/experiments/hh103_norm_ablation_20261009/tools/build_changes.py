"""Apply narrow, asserted edits to a fresh copy of the completed baseline."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / 'src').exists():
    raise RuntimeError('src already exists; refusing to overwrite it')
shutil.copytree(ROOT / 'original/src', ROOT / 'src')

def replace(path, old, new, count=1):
    text = path.read_text()
    assert text.count(old) == count, (path, old, text.count(old))
    path.write_text(text.replace(old, new))

tm = ROOT / 'src/model/timemixer.py'
replace(tm, '        self.non_norm = non_norm\n',
        '        self.non_norm = non_norm\n        self.enabled = True\n')
replace(tm, "    def forward(self, x, mode='norm', valid_mask=None):\n",
        "    def forward(self, x, mode='norm', valid_mask=None):\n"
        "        # Disable BOTH standardization and affine/inverse operations.\n"
        "        if not self.enabled:\n"
        "            return x\n")

dual = ROOT / 'src/casas/dual_tower_model.py'
replace(dual, "    timemixer_denorm_mode: str = 'legacy'  # legacy | inverse_affine\n",
        "    timemixer_denorm_mode: str = 'legacy'  # legacy | inverse_affine\n"
        "    timemixer_internal_normalization: bool = True\n"
        "    sample_device_normalization: bool = False\n")
replace(dual, '            normalize_layer.denorm_mode = denorm_mode\n',
        '            normalize_layer.denorm_mode = denorm_mode\n'
        '            normalize_layer.enabled = bool(cfg.timemixer_internal_normalization)\n'
        '            if not normalize_layer.enabled:\n'
        '                normalize_layer.requires_grad_(False)\n')
replace(dual, '    def forward(self, batch: dict) -> dict:\n',
        '    def forward(self, batch: dict) -> dict:\n'
        '        if not self.cfg.sample_device_normalization:\n'
        '            return self._forward_core(batch)\n'
        '        if self.cfg.timemixer_internal_normalization:\n'
        '            raise ValueError("Sample-device ablation requires internal normalization disabled")\n'
        '        if (self.prediction_mode != "query_decoder"\n'
        '                or self.query_decoder_mode != "metadata_attention_hypernetwork"\n'
        '                or self.cfg.context_backbone != "timemixer_full"):\n'
        '            raise ValueError("Sample-device ablation is validated for E3a MAHV only")\n'
        '        from .sample_device_normalization import normalize_context, restore_queries\n'
        '        normalized_batch, stats = normalize_context(batch, self.cfg.num_sensors)\n'
        '        outputs = self._forward_core(normalized_batch)\n'
        '        outputs["prediction"] = restore_queries(outputs["prediction"], batch, stats)\n'
        '        # The unused fixed-slot head has no guaranteed query-device alignment.\n'
        '        if "timemixer_predicted_steps" in outputs:\n'
        '            outputs["sample_normalized_timemixer_predicted_steps"] = outputs.pop(\n'
        '                "timemixer_predicted_steps")\n'
        '        return outputs\n\n'
        '    def _forward_core(self, batch: dict) -> dict:\n')

train = ROOT / 'src/train.py'
replace(train, '    dual_cfg = DualTowerConfig(\n',
        '    dual_cfg = DualTowerConfig(\n'
        '        timemixer_internal_normalization=bool(model_cfg.get("timemixer_internal_normalization", True)),\n'
        '        sample_device_normalization=bool(model_cfg.get("sample_device_normalization", False)),\n')
# Save the ablation switches wherever runtime model metadata are summarized.
replace(train, "            'timemixer_denorm_mode': model_cfg_runtime.get(\n",
        "            'timemixer_internal_normalization': model_cfg_runtime.get('timemixer_internal_normalization', True),\n"
        "            'sample_device_normalization': model_cfg_runtime.get('sample_device_normalization', False),\n"
        "            'timemixer_denorm_mode': model_cfg_runtime.get(\n", count=3)
shutil.copy2(ROOT / 'tools/sample_device_normalization.py', ROOT / 'src/casas/sample_device_normalization.py')
print('Prepared independent source copy with normalization ablations.')
