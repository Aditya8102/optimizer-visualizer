import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'

export const gd: Optimizer = {
  name: 'Gradient Descent',
  color: '#ef476f',
  state: createBaseState(),
  step: (state, grad, params, t) => {
    const x = state.x - params.lr * grad.gx
    const y = state.y - params.lr * grad.gy

    return {
      ...state,
      x,
      y,
      vx: 0,
      vy: 0,
      lookaheadX: state.x,
      lookaheadY: state.y,
      step: t,
    }
  },
}
