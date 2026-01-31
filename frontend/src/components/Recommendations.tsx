'use client'

import { motion } from 'framer-motion'
import { Shield, AlertCircle, CheckCircle, Info } from 'lucide-react'

interface RecommendationsProps {
  data: any
}

export default function Recommendations({ data }: RecommendationsProps) {
  const recommendations = data?.recommendations || [
    { type: 'warning', text: 'Limit outdoor activities' },
    { type: 'info', text: 'Use N95 masks outdoors' },
    { type: 'success', text: 'Indoor air quality good' },
    { type: 'info', text: 'Check forecast before planning' },
  ]

  const getColors = (type: string) => {
    switch (type) {
      case 'warning': return { bg: 'bg-amber-50', border: 'border-amber-200', text: 'text-amber-700', icon: 'text-amber-500' }
      case 'success': return { bg: 'bg-green-50', border: 'border-green-200', text: 'text-green-700', icon: 'text-green-500' }
      default: return { bg: 'bg-blue-50', border: 'border-blue-200', text: 'text-blue-700', icon: 'text-blue-500' }
    }
  }

  const getIcon = (type: string) => {
    switch (type) {
      case 'warning': return AlertCircle
      case 'success': return CheckCircle
      default: return Info
    }
  }

  return (
    <motion.div
      initial={{ opacity: 0, x: 20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: 0.4 }}
      className="glass rounded-3xl p-6 md:p-8"
    >
      <h2 className="text-2xl font-bold mb-6">Health Recommendations</h2>
      
      <div className="space-y-4">
        {recommendations.map((rec, index) => {
          const colors = getColors(rec.type)
          const Icon = getIcon(rec.type)
          
          return (
            <motion.div
              key={index}
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.5 + index * 0.1 }}
              whileHover={{ scale: 1.02, x: 5 }}
              className={`${colors.bg} ${colors.border} border-l-4 rounded-xl p-4 flex items-start gap-3`}
            >
              <Icon className={`w-5 h-5 ${colors.icon} flex-shrink-0 mt-0.5`} />
              <p className={`${colors.text} font-medium text-sm`}>{rec.text}</p>
            </motion.div>
          )
        })}
      </div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 1 }}
        className="mt-6 p-4 bg-gradient-to-r from-primary/10 to-secondary/10 rounded-xl"
      >
        <p className="text-sm text-slate-700">
          <span className="font-bold">Tip:</span> Air quality typically improves after rainfall and worsens during rush hours.
        </p>
      </motion.div>
    </motion.div>
  )
}
