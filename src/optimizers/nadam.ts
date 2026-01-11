import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'

export const nadam: Optimizer = {
  name: 'Nadam',
  color: '#f94144',
  state: createBaseState(),
  step: (state, grad, params, t) => {
    const mX = params.beta1 * state.mX + (1 - params.beta1) * grad.gx
    const mY = params.beta1 * state.mY + (1 - params.beta1) * grad.gy
    const vX = params.beta2 * state.vX + (1 - params.beta2) * grad.gx * grad.gx
    const vY = params.beta2 * state.vY + (1 - params.beta2) * grad.gy * grad.gy

    const mHatX = mX / (1 - Math.pow(params.beta1, t))
    const mHatY = mY / (1 - Math.pow(params.beta1, t))
    const vHatX = vX / (1 - Math.pow(params.beta2, t))
    const vHatY = vY / (1 - Math.pow(params.beta2, t))

    const nesterovX =
      params.beta1 * mHatX +
      ((1 - params.beta1) * grad.gx) / (1 - Math.pow(params.beta1, t))
    const nesterovY =
      params.beta1 * mHatY +
      ((1 - params.beta1) * grad.gy) / (1 - Math.pow(params.beta1, t))

    const x = state.x - (params.lr * nesterovX) / (Math.sqrt(vHatX) + params.epsilon)
    const y = state.y - (params.lr * nesterovY) / (Math.sqrt(vHatY) + params.epsilon)

    return {
      ...state,
      x,
      y,
      mX,
      mY,
      vX,
      vY,
      mHatX,
      mHatY,
      vHatX,
      vHatY,
      vx: 0,
      vy: 0,
      lookaheadX: state.lookaheadX,
      lookaheadY: state.lookaheadY,
      step: t,
    }
  },
}
