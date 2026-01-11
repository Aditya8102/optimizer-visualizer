import { useEffect, useRef, type MutableRefObject } from 'react'
import type { OptimizerInstance } from '../types/optimizer'

interface StepCounterProps {
  instancesRef: MutableRefObject<OptimizerInstance[]>
}

export const StepCounter = ({ instancesRef }: StepCounterProps) => {
  const valueRef = useRef<HTMLSpanElement | null>(null)

  useEffect(() => {
    let raf = 0
    const tick = () => {
      const maxStep = instancesRef.current.reduce(
        (acc, instance) => Math.max(acc, instance.state.step),
        0
      )
      if (valueRef.current) {
        valueRef.current.textContent = `${maxStep}`
      }
      raf = requestAnimationFrame(tick)
    }

    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [instancesRef])

  return (
    <div className="step-indicator">
      <span>Step</span>
      <strong ref={valueRef}>0</strong>
    </div>
  )
}
