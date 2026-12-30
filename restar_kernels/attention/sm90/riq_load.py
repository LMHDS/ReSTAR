"""TMA loads history and current from distinct allocations."""
from typing import Callable
import cutlass.cute as cute
from cutlass import Int32
@cute.jit
def load_exact(current_fn:Callable,history_fn:Callable,nh:Int32,src_idx:Int32,producer_state):
    if src_idx<nh:
        history_fn(src_idx=src_idx,producer_state=producer_state)
    else:
        current_fn(src_idx=src_idx-nh,producer_state=producer_state)
