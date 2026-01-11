import {
  defaultHyperParams,
  type BaseOptimizerKey,
  type HyperParams,
  type OptimizerDefinition,
  type ParamControl,
} from '../types/optimizer'
import {
  adagrad,
  adam,
  adamw,
  gd,
  minibatch,
  momentum,
  nadam,
  nag,
  rmsprop,
  sgd,
} from './index'

const makeParams = (overrides: Partial<HyperParams>): HyperParams => ({
  ...defaultHyperParams,
  ...overrides,
})

const DEFAULT_LR = 0.01
const DEFAULT_ADAPTIVE_LR = 0.001
const DEFAULT_MOMENTUM = 0.9
const DEFAULT_BETA1 = 0.9
const DEFAULT_BETA2 = 0.999
const DEFAULT_RMSPROP_BETA2 = 0.9
const DEFAULT_WEIGHT_DECAY = 0.01
const DEFAULT_NOISE = 0.1
const DEFAULT_BATCH_SIZE = 32

const LR_RANGE = { min: 1e-5, max: 0.2, step: 1e-5 }
const MOMENTUM_RANGE = { min: 0.5, max: 0.99, step: 0.01 }
const BETA1_RANGE = { min: 0.5, max: 0.99, step: 0.01 }
const BETA2_RANGE = { min: 0.8, max: 0.9999, step: 0.0005 }
const NOISE_RANGE = { min: 0, max: 0.6, step: 0.01 }
const BATCH_RANGE = { min: 1, max: 256, step: 1 }
const WEIGHT_DECAY_RANGE = { min: 0, max: 0.2, step: 0.002 }

const lrControl: ParamControl = {
  key: 'lr',
  label: 'Learning rate',
  ...LR_RANGE,
}

const momentumControl: ParamControl = {
  key: 'momentum',
  label: 'Momentum (beta)',
  ...MOMENTUM_RANGE,
}

const beta1Control: ParamControl = {
  key: 'beta1',
  label: 'Beta1',
  ...BETA1_RANGE,
}

const beta2Control: ParamControl = {
  key: 'beta2',
  label: 'Beta2',
  ...BETA2_RANGE,
}

const noiseControl: ParamControl = {
  key: 'noise',
  label: 'Gradient noise',
  ...NOISE_RANGE,
}

const batchControl: ParamControl = {
  key: 'batchSize',
  label: 'Batch size',
  ...BATCH_RANGE,
}

const weightDecayControl: ParamControl = {
  key: 'weightDecay',
  label: 'Weight decay',
  ...WEIGHT_DECAY_RANGE,
}

export const optimizerCatalog: Record<BaseOptimizerKey, OptimizerDefinition> = {
  gd: {
    key: 'gd',
    name: gd.name,
    optimizer: gd,
    baseColor: '#ef476f',
    description: 'Full-batch gradient descent on the exact landscape gradient.',
    defaultParams: makeParams({ lr: DEFAULT_LR }),
    usesMomentum: false,
    usesLookahead: false,
    controls: [lrControl],
  },
  sgd: {
    key: 'sgd',
    name: sgd.name,
    optimizer: sgd,
    baseColor: '#f78c6b',
    description: 'Pure stochastic gradient descent with high-variance gradients.',
    defaultParams: makeParams({
      lr: DEFAULT_LR,
      noise: DEFAULT_NOISE,
      batchSize: DEFAULT_BATCH_SIZE,
    }),
    usesMomentum: false,
    usesLookahead: false,
    controls: [lrControl, noiseControl, batchControl],
  },
  minibatch: {
    key: 'minibatch',
    name: minibatch.name,
    optimizer: minibatch,
    baseColor: '#f4a261',
    description: 'Mini-batch gradient descent with reduced gradient noise.',
    defaultParams: makeParams({
      lr: DEFAULT_LR,
      noise: DEFAULT_NOISE,
      batchSize: DEFAULT_BATCH_SIZE,
    }),
    usesMomentum: false,
    usesLookahead: false,
    controls: [lrControl, noiseControl, batchControl],
  },
  momentum: {
    key: 'momentum',
    name: momentum.name,
    optimizer: momentum,
    baseColor: '#06d6a0',
    description: 'SGD with classical momentum accumulation.',
    defaultParams: makeParams({ lr: DEFAULT_LR, momentum: DEFAULT_MOMENTUM }),
    usesMomentum: true,
    usesLookahead: false,
    controls: [lrControl, momentumControl],
  },
  nag: {
    key: 'nag',
    name: nag.name,
    optimizer: nag,
    baseColor: '#118ab2',
    description: 'Nesterov accelerated gradient with look-ahead gradient.',
    defaultParams: makeParams({ lr: DEFAULT_LR, momentum: DEFAULT_MOMENTUM }),
    usesMomentum: true,
    usesLookahead: true,
    lookaheadMode: 'nag',
    controls: [lrControl, momentumControl],
  },
  adagrad: {
    key: 'adagrad',
    name: adagrad.name,
    optimizer: adagrad,
    baseColor: '#ffd166',
    description: 'AdaGrad scales updates by accumulated squared gradients.',
    defaultParams: makeParams({ lr: DEFAULT_LR }),
    usesMomentum: false,
    usesLookahead: false,
    controls: [lrControl],
  },
  rmsprop: {
    key: 'rmsprop',
    name: rmsprop.name,
    optimizer: rmsprop,
    baseColor: '#8d99ae',
    description: 'RMSprop uses an exponential moving average of squared gradients.',
    defaultParams: makeParams({
      lr: DEFAULT_ADAPTIVE_LR,
      beta2: DEFAULT_RMSPROP_BETA2,
    }),
    usesMomentum: false,
    usesLookahead: false,
    controls: [lrControl, beta2Control],
  },
  adam: {
    key: 'adam',
    name: adam.name,
    optimizer: adam,
    baseColor: '#9b5de5',
    description: 'Adam combines momentum and RMSprop with bias correction.',
    defaultParams: makeParams({
      lr: DEFAULT_ADAPTIVE_LR,
      beta1: DEFAULT_BETA1,
      beta2: DEFAULT_BETA2,
    }),
    usesMomentum: false,
    usesLookahead: false,
    controls: [lrControl, beta1Control, beta2Control],
  },
  adamw: {
    key: 'adamw',
    name: adamw.name,
    optimizer: adamw,
    baseColor: '#4cc9f0',
    description: 'AdamW uses decoupled weight decay for better generalization.',
    defaultParams: makeParams({
      lr: DEFAULT_ADAPTIVE_LR,
      beta1: DEFAULT_BETA1,
      beta2: DEFAULT_BETA2,
      weightDecay: DEFAULT_WEIGHT_DECAY,
    }),
    usesMomentum: false,
    usesLookahead: false,
    controls: [lrControl, beta1Control, beta2Control, weightDecayControl],
  },
  nadam: {
    key: 'nadam',
    name: nadam.name,
    optimizer: nadam,
    baseColor: '#f94144',
    description: 'Nadam adds Nesterov look-ahead to Adam updates.',
    defaultParams: makeParams({
      lr: DEFAULT_ADAPTIVE_LR,
      beta1: DEFAULT_BETA1,
      beta2: DEFAULT_BETA2,
    }),
    usesMomentum: false,
    usesLookahead: true,
    lookaheadMode: 'nadam',
    controls: [lrControl, beta1Control, beta2Control],
  },
}
