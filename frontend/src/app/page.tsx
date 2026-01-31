'use client'

import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import Header from '@/components/Header'
import MetricsGrid from '@/components/MetricsGrid'
import ForecastChart from '@/components/ForecastChart'
import PollutionMap from '@/components/PollutionMap'
import Recommendations from '@/components/Recommendations'
import Explanations from '@/components/Explanations'
import { fetchAirQualityData } from '@/lib/api'

export default function Home() {
  const [city, setCity] = useState('Delhi')
  const [persona, setPersona] = useState('General Public')
  const [data, setData] = useState<any>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const loadData = async () => {
      setLoading(true)
      const result = await fetchAirQualityData(city, persona)
      setData(result)
      setLoading(false)
    }
    loadData()
  }, [city, persona])

  return (
    <main className="min-h-screen p-4 md:p-8">
      <div className="max-w-7xl mx-auto space-y-6">
        <Header city={city} onCityChange={setCity} persona={persona} onPersonaChange={setPersona} />
        
        {loading ? (
          <LoadingState />
        ) : (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="space-y-6"
          >
            <MetricsGrid data={data} />
            <Explanations explanations={data?.explanations} />
            <ForecastChart data={data} />
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <PollutionMap city={city} data={data} />
              <Recommendations data={data} />
            </div>
          </motion.div>
        )}
      </div>
    </main>
  )
}

function LoadingState() {
  return (
    <div className="flex items-center justify-center h-96">
      <motion.div
        animate={{ rotate: 360 }}
        transition={{ duration: 1, repeat: Infinity, ease: 'linear' }}
        className="w-16 h-16 border-4 border-primary border-t-transparent rounded-full"
      />
    </div>
  )
}
