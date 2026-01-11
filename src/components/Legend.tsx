import { useState } from 'react'
import type { OptimizerInstance } from '../types/optimizer'
import { optimizerCatalog } from '../optimizers/catalog'

interface LegendProps {
  instances: OptimizerInstance[]
}

export const Legend = ({ instances }: LegendProps) => {
  const [collapsed, setCollapsed] = useState(false)

  return (
    <div className={`legend ${collapsed ? 'legend--collapsed' : ''}`}>
      <div className="legend-header">
        <h3>Legend</h3>
        <button
          className="legend-toggle"
          onClick={() => setCollapsed((value) => !value)}
        >
          {collapsed ? 'Expand' : 'Collapse'}
        </button>
      </div>
      <div className="legend-items">
        {instances.map((instance) => {
          const definition = optimizerCatalog[instance.baseOptimizer]
          return (
            <div
              className={`legend-item ${
                instance.visible ? '' : 'legend-item--muted'
              }`}
              key={instance.id}
              title={definition.description}
            >
              <span className="color-dot" style={{ background: instance.color }} />
              <span>{instance.label}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}
