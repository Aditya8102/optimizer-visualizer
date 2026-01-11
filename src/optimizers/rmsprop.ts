import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'

export const rmsprop: Optimizer = {
  name: 'RMSprop',
  color: '#8d99ae',
  state: createBaseState(),
  step: (state, grad, params, t) => {
    const vX = params.beta2 * state.vX + (1 - params.beta2) * grad.gx * grad.gx
    const vY = params.beta2 * state.vY + (1 - params.beta2) * grad.gy * grad.gy

    const x = state.x - (params.lr * grad.gx) / (Math.sqrt(vX) + params.epsilon)
    const y = state.y - (params.lr * grad.gy) / (Math.sqrt(vY) + params.epsilon)

    return {
      ...state,
      x,
      y,
      vX,
      vY,
      vx: 0,
      vy: 0,
      lookaheadX: state.x,
      lookaheadY: state.y,
      step: t,
    }
  },
}
