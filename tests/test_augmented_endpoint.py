"""Unified endpoint handling for fixed-order interior nodes."""
import pytest
from aimusic.core.core_types import BeatState, Edge, Layer, EndpointDistribution, augment_state
from aimusic.core.config import SBConfig
from aimusic.planning.graph import SparseGraph, GraphDiagnostics
from aimusic.planning.endpoint_feasibility import solve_endpoint_bridge, EndpointFallbackPolicy, EndpointReachabilityError

def state(n):
    return BeatState(0,0,0,n,0,0,0,0)

def graph():
    a,b,c,d,x,y = (state(n) for n in (0,1,2,3,4,5))
    ax=augment_state((a,x),memory_order=3)
    by=augment_state((b,y),memory_order=3)
    layers=(Layer(0,(a,b)),Layer(1,(ax,by)),Layer(2,(c,d)))
    edges=((Edge(0,a,ax,0.0),Edge(0,b,by,0.0)),(Edge(1,ax,c,0.0),))
    return SparseGraph(layers=layers,edges_by_time=edges,diagnostics=GraphDiagnostics(layer_sizes=(2,2,2),layer_diagnostics=())),layers

def test_drop_unreachable_start_and_terminal():
    g,l=graph()
    result=solve_endpoint_bridge(g,EndpointDistribution(l[0],(.5,.5)),EndpointDistribution(l[2],(.5,.5)),sb_config=SBConfig(horizon_t=2,memory_order=3),policy=EndpointFallbackPolicy.DROP_UNREACHABLE_ONLY)
    assert result.solution.trace.converged
    assert result.resolution.request_modified
    assert 'individual_removal' in result.resolution.modifications
    assert len(result.graph.layers[0].states)==1
    assert len(result.graph.layers[-1].states)==1
    assert result.start_mass.max_abs_realized_error < 1e-6
    assert result.end_mass.max_abs_realized_error < 1e-6

def test_strict_rejects_unreachable():
    g,l=graph()
    with pytest.raises(EndpointReachabilityError):
        solve_endpoint_bridge(g,EndpointDistribution(l[0],(.5,.5)),EndpointDistribution(l[2],(.5,.5)),sb_config=SBConfig(horizon_t=2,memory_order=3),policy=EndpointFallbackPolicy.STRICT)

def test_layer_homogeneity():
    a=state(0)
    with pytest.raises(ValueError):
        Layer(0,(a,augment_state((a,),memory_order=3)))
    with pytest.raises(ValueError):
        Layer(1,(augment_state((a,),memory_order=3),augment_state((a,),memory_order=2)))

def test_bos_and_exact_prior_order():
    from aimusic.scoring.priors import build_prior_context, require_supported_memory_model, NeuralPrior
    from aimusic.core.config import NeuralPriorConfig
    a=state(0)
    ctx=build_prior_context(a,time_index=0,end_time=3,history=(a,),memory_order=3)
    assert ctx.memory_order == 3
    assert ctx.bos_padding == 2
    assert ctx.history_window() == (None,None,a)
    assert ('history_bos_padding','2') in ctx.metadata
    prior=NeuralPrior(config=NeuralPriorConfig(memory_order=3))
    require_supported_memory_model(prior,3)
    with pytest.raises(ValueError):
        require_supported_memory_model(prior,2)
