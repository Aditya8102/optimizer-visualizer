import { useState } from 'react'
import type { BaseOptimizerKey, OptimizerInstance } from '../types/optimizer'
import { optimizerCatalog } from '../optimizers/catalog'

interface ComparisonPanelProps {
  instances: OptimizerInstance[]
  onAdd: (base: BaseOptimizerKey) => void
  onToggleVisibility: (id: string, visible: boolean) => void
  onLabelChange: (id: string, label: string) => void
  onColorChange: (id: string, color: string) => void
  onRemove: (id: string) => void
}

export const ComparisonPanel = ({
  instances,
  onAdd,
  onToggleVisibility,
  onLabelChange,
  onColorChange,
  onRemove,
}: ComparisonPanelProps) => {
  const options = Object.values(optimizerCatalog)
  const [selection, setSelection] = useState<BaseOptimizerKey>('adam')

  return (
    <div className="comparison-panel">
      <div className="panel-header">
        <h2>Custom Optimizer Comparison</h2>
        <p className="muted">
          Mix optimizer families or compare the same optimizer with different
          hyperparameters.
        </p>
      </div>

      <div className="comparison-selector">
        <select
          value={selection}
          onChange={(event) => setSelection(event.target.value as BaseOptimizerKey)}
        >
          {options.map((option) => (
            <option value={option.key} key={option.key}>
              {option.name}
            </option>
          ))}
        </select>
        <button className="primary" onClick={() => onAdd(selection)}>
          Add to Comparison
        </button>
      </div>

      <div className="instance-grid">
        {instances.map((instance) => {
          const definition = optimizerCatalog[instance.baseOptimizer]
          return (
            <div className="instance-card" key={instance.id}>
              <header className="instance-header">
                <span className="color-dot" style={{ background: instance.color }} />
                <input
                  className="instance-label"
                  value={instance.label}
                  onChange={(event) => onLabelChange(instance.id, event.target.value)}
                />
                <span className="instance-badge">{definition.name}</span>
              </header>
              <div className="instance-controls">
                <label className="toggle-row compact">
                  <input
                    type="checkbox"
                    checked={instance.visible}
                    onChange={(event) =>
                      onToggleVisibility(instance.id, event.target.checked)
                    }
                  />
                  <span>Visible</span>
                </label>
                <label className="color-picker">
                  <span>Color</span>
                  <input
                    type="color"
                    value={instance.color}
                    onChange={(event) =>
                      onColorChange(instance.id, event.target.value)
                    }
                  />
                </label>
                <button className="ghost danger" onClick={() => onRemove(instance.id)}>
                  Remove
                </button>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
