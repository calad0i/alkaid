from .const_prop import propagate_constants
from .out_reg import demote_output_regs

__all__ = ['demote_output_regs', 'propagate_constants']
