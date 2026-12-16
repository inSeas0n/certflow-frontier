-- Negative Control 09 (`ATK-11`): Shared-tile reuse schedule missing WAR `__syncthreads()` must fail `checkKernelGuardWF`.
import CertFlow
open CertFlow

theorem neg_09_missing_sm89_war_barrier :
    checkKernelGuardWF 16
      [PtxOp.storeShared 0, PtxOp.syncThreads, PtxOp.loadShared 0, PtxOp.storeShared 0] = true := by
  decide
