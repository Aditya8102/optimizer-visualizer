import { useRef, useState } from 'react'
import { createLandscape, getDefaultStartPoint } from './landscape/loss'
import {
  createBaseState,
  createHistoryStore,
  type BaseOptimizerKey,
  type HyperParams,
  type OptimizerInstance,
  type OptimizerRuntimeStats,
} from './types/optimizer'
import { optimizerCatalog } from './optimizers/catalog'
import { shadeColor } from './utils/colors'
import { ComparisonPanel } from './components/ComparisonPanel'
import { HyperparameterControls } from './components/HyperparameterControls'
import { Legend } from './components/Legend'
import { LiveStatusGraphs } from './components/LiveStatusGraphs'
import { OptimizerCanvas } from './components/OptimizerCanvas'
import { OptimizerStats } from './components/OptimizerStats'
import { StepCounter } from './components/StepCounter'
import './App.css'

const initialOptimizers: BaseOptimizerKey[] = [
  'gd',
  'sgd',
  'minibatch',
  'momentum',
  'nag',
  'adagrad',
  'rmsprop',
  'adam',
  'adamw',
  'nadam',
]

const DEFAULT_SPEED = 8
const SPEED_RANGE = { min: 0.2, max: 20, step: 0.2 }
const HISTORY_LENGTH = 300

export const App = () => {
  const [landscape, setLandscape] = useState(() => createLandscape())
  const [isPlaying, setIsPlaying] = useState(true)
  const [speed, setSpeed] = useState(DEFAULT_SPEED)
  const [stepSignal, setStepSignal] = useState(0)
  const [resetSignal, setResetSignal] = useState(0)
  const [showContours, setShowContours] = useState(true)
  const [stats, setStats] = useState<OptimizerRuntimeStats[]>([])
  const [instancesVersion, setInstancesVersion] = useState(0)

  const idRef = useRef(0)
  const historyRef = useRef(createHistoryStore(HISTORY_LENGTH))
  const instancesRef = useRef<OptimizerInstance[]>([])

  const createInstance = (
    base: BaseOptimizerKey,
    overrides: Partial<HyperParams> = {}
  ): OptimizerInstance => {
    const start = getDefaultStartPoint(landscape)
    const definition = optimizerCatalog[base]
    const existing = instancesRef.current.filter(
      (instance) => instance.baseOptimizer === base
    ).length
    const hyperparams = { ...definition.defaultParams, ...overrides }
    const color = shadeColor(definition.baseColor, existing)
    const label = `${definition.name} #${existing + 1}`
    const id = `inst-${idRef.current}`
    idRef.current += 1

    return {
      id,
      baseOptimizer: base,
      label,
      color,
      hyperparams,
      state: createBaseState(start.x, start.y),
      visible: true,
    }
  }

  if (instancesRef.current.length === 0) {
    initialOptimizers.forEach((base) => {
      instancesRef.current.push(createInstance(base))
    })
  }

  const instances = instancesRef.current

  const notifyInstanceChange = () => {
    setInstancesVersion((value) => value + 1)
  }

  const addInstance = (base: BaseOptimizerKey) => {
    instancesRef.current.push(createInstance(base))
    notifyInstanceChange()
  }

  const updateInstance = (id: string, updates: Partial<OptimizerInstance>) => {
    const instance = instancesRef.current.find((item) => item.id === id)
    if (!instance) return
    Object.assign(instance, updates)
    notifyInstanceChange()
  }

  const updateInstanceParams = (
    id: string,
    key: keyof HyperParams,
    value: number
  ) => {
    const instance = instancesRef.current.find((item) => item.id === id)
    if (!instance) return
    instance.hyperparams = { ...instance.hyperparams, [key]: value }
    notifyInstanceChange()
  }

  const removeInstance = (id: string) => {
    instancesRef.current = instancesRef.current.filter((item) => item.id !== id)
    notifyInstanceChange()
  }

  const handleResetAll = () => {
    setResetSignal((value) => value + 1)
  }

  const handleNewLandscape = () => {
    setLandscape(createLandscape())
    setResetSignal((value) => value + 1)
  }

  const handleStep = () => {
    setStepSignal((value) => value + 1)
  }

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <p className="eyebrow">Optimizer Atlas</p>
          <h1>First-order Optimizer Behavior Lab</h1>
          <p className="subtitle">
            Compare momentum and adaptive optimizers on the same non-convex surface.
          </p>
        </div>
      </header>

      <main className="app-main">
        <section className="left-panel">
          <div className="playback-panel">
            <div className="panel-header panel-header--split">
              <div>
                <h3>Playback</h3>
                <p className="muted">Simulation controls and speed.</p>
              </div>
              <StepCounter instancesRef={instancesRef} />
            </div>
            <div className="button-row playback-buttons">
              <button
                className="primary"
                onClick={() => setIsPlaying((value) => !value)}
              >
                {isPlaying ? 'Pause' : 'Play'}
              </button>
              <button className="ghost" onClick={handleStep}>
                Step
              </button>
              <button className="ghost" onClick={handleResetAll}>
                Reset
              </button>
              <button className="ghost" onClick={handleNewLandscape}>
                New Landscape
              </button>
            </div>
            <div className="playback-settings">
              <label className="inline-range">
                <span>Steps/sec</span>
                <input
                  type="range"
                  min={SPEED_RANGE.min}
                  max={SPEED_RANGE.max}
                  step={SPEED_RANGE.step}
                  value={speed}
                  onChange={(event) => setSpeed(Number(event.target.value))}
                />
                <span className="param-value">{speed.toFixed(1)}</span>
              </label>
              <label className="toggle-row compact">
                <input
                  type="checkbox"
                  checked={showContours}
                  onChange={() => setShowContours((value) => !value)}
                />
                <span>Contours</span>
              </label>
            </div>
          </div>
          <div className="canvas-panel">
            <div className="canvas-stage">
              <OptimizerCanvas
                landscape={landscape}
                instancesRef={instancesRef}
                instancesVersion={instancesVersion}
                isPlaying={isPlaying}
                speed={speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                showContours={showContours}
                historyRef={historyRef}
                onStatsUpdate={setStats}
              />
              <Legend instances={instances} />
            </div>
          </div>
          <OptimizerStats stats={stats} instances={instances} />
        </section>

        <aside className="side-panel">
          <HyperparameterControls
            instances={instances}
            onParamChange={updateInstanceParams}
          />
          <LiveStatusGraphs
            instances={instances}
            instancesRef={instancesRef}
            historyRef={historyRef}
          />
          <ComparisonPanel
            instances={instances}
            onAdd={addInstance}
            onToggleVisibility={(id, visible) =>
              updateInstance(id, { visible })
            }
            onLabelChange={(id, label) => updateInstance(id, { label })}
            onColorChange={(id, color) => updateInstance(id, { color })}
            onRemove={removeInstance}
          />
        </aside>
      </main>
    </div>
  )
}
