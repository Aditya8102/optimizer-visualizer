import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'

export const nag: Optimizer = {
  name: 'Nesterov (NAG)',
  color: '#118ab2',
  state: createBaseState(),
  step: (state, grad, params, t) => {
    const vx = params.momentum * state.vx + grad.gx
    const vy = params.momentum * state.vy + grad.gy

    const x = state.x - params.lr * vx
    const y = state.y - params.lr * vy

    return {
      ...state,
      x,
      y,
      vx,
      vy,
      lookaheadX: state.lookaheadX,
      lookaheadY: state.lookaheadY,
      step: t,
    }
  },
}
