import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'
import { noisyGradient } from '../utils/noise'

export const minibatch: Optimizer = {
  name: 'Mini-batch GD',
  color: '#f4a261',
  state: createBaseState(),
  step: (state, grad, params, t) => {
    const noisy = noisyGradient(grad, params.noise, params.batchSize)

    const x = state.x - params.lr * noisy.gx
    const y = state.y - params.lr * noisy.gy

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
