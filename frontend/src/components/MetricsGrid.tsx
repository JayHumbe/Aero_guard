'use client'

import { motion } from 'framer-motion'
import { Activity, TrendingUp, AlertTriangle, Wind } from 'lucide-react'

interface MetricsGridProps {
  data: any
}

export default function MetricsGrid({ data }: MetricsGridProps) {
  const metrics = [
    {
      label: 'Current PM2.5',
      value: data?.current || 75,
      unit: 'µg/m³',
      icon: Activity,
      color: 'from-blue-500 to-cyan-500',
    },
    {
      label: '6h Forecast',
      value: data?.forecast6h || 82,
      unit: 'µg/m³',
      icon: TrendingUp,
      color: 'from-purple-500 to-pink-500',
    },
    {
      label: 'AQI Level',
      value: data?.aqi || 'Moderate',
      unit: '',
      icon: AlertTriangle,
      color: 'from-amber-500 to-orange-500',
    },
    {
      label: '24h Average',
      value: data?.avg24h || 68,
      unit: 'µg/m³',
      icon: Wind,
      color: 'from-green-500 to-emerald-500',
    },
  ]

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
      {metrics.map((metric, index) => (
        <motion.div
          key={metric.label}
          initial={{ opacity: 0, scale: 0.9 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: index * 0.1 }}
          whileHover={{ scale: 1.05, y: -5 }}
          className="glass rounded-2xl p-6 relative overflow-hidden group"
        >
          <motion.div
            className={`absolute inset-0 bg-gradient-to-br ${metric.color} opacity-0 group-hover:opacity-10 transition-opacity`}
          />
          
          <div className="relative z-10">
            <div className="flex items-center justify-between mb-4">
              <metric.icon className="w-8 h-8 text-slate-400" />
              <motion.div
                animate={{ scale: [1, 1.2, 1] }}
                transition={{ duration: 2, repeat: Infinity }}
                className={`w-2 h-2 rounded-full bg-gradient-to-r ${metric.color}`}
              />
            </div>
            
            <div className="space-y-1">
              <p className="text-sm text-slate-600 font-medium">{metric.label}</p>
              <div className="flex items-baseline gap-2">
                <motion.span
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="text-3xl font-bold"
                >
                  {metric.value}
                </motion.span>
                <span className="text-sm text-slate-500">{metric.unit}</span>
              </div>
            </div>
          </div>
        </motion.div>
      ))}
    </div>
  )
}
