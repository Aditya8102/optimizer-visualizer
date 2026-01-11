import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'

export const adagrad: Optimizer = {
  name: 'AdaGrad',
  color: '#ffd166',
  state: createBaseState(),
  step: (state, grad, params, t) => {
    const accX = state.accX + grad.gx * grad.gx
    const accY = state.accY + grad.gy * grad.gy

    const x = state.x - (params.lr * grad.gx) / (Math.sqrt(accX) + params.epsilon)
    const y = state.y - (params.lr * grad.gy) / (Math.sqrt(accY) + params.epsilon)

    return {
      ...state,
      x,
      y,
      accX,
      accY,
      vx: 0,
      vy: 0,
      lookaheadX: state.x,
      lookaheadY: state.y,
      step: t,
    }
  },
}
