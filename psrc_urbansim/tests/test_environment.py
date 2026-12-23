import inspect

from urbansim.models.transition import TabularTotalsTransition


def test_urbansim_is_the_psrc_fork():
    """The transition models need options that the PyPI release of urbansim does not have."""
    parameters = inspect.signature(TabularTotalsTransition).parameters
    assert "sampling_threshold" in parameters, "installed urbansim lacks the transition_updates changes"
