import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'

export const momentum: Optimizer = {
  name: 'Momentum',
  color: '#06d6a0',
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
      lookaheadX: state.x,
      lookaheadY: state.y,
      step: t,
    }
  },
}
