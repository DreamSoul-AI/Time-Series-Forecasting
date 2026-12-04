import importlib.util
from pathlib import Path
import pytest
spec = importlib.util.spec_from_file_location('queue_after_b', Path(__file__).resolve().parents[1] / 'queue_after_b.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def test_predecessor_requires_both_exported_arms():
    completed = dict(status='completed', training_exit_code=0, evaluation_exit_code=0)
    assert not queue.ready(dict(status='running', arms={'sample_loss': completed}))
    assert not queue.ready(dict(status='completed', arms={'sample_loss': completed}))
    assert not queue.ready(dict(status='completed', arms={'sample_loss': completed, 'no_sample': dict(status='completed', training_exit_code=0)}))
    assert queue.ready(dict(status='completed', arms={'sample_loss': completed, 'no_sample': completed}))
    with pytest.raises(RuntimeError, match='failed'):
        queue.ready(dict(status='failed'))
