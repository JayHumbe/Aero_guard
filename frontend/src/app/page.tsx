'use client'

import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import Header from '@/components/Header'
import AQIHeroCard from '@/components/AQIHeroCard'
import PersonalizedGreeting from '@/components/PersonalizedGreeting'
import PersonaTips from '@/components/PersonaTips'
import PollutantRadial from '@/components/PollutantRadial'
import ForecastChart from '@/components/ForecastChart'
import PollutionMap from '@/components/PollutionMap'
import AnimatedBackground from '@/components/AnimatedBackground'
import { fetchAirQualityData } from '@/lib/api'

// Animation variants for cards
const cardVariants = {
  hidden: { opacity: 0, y: 30, scale: 0.95 },
  visible: (delay: number) => ({
    opacity: 1,
    y: 0,
    scale: 1,
    transition: {
      delay,
      duration: 0.5,
      ease: [0.25, 0.46, 0.45, 0.94],
    },
  }),
  hover: {
    y: -5,
    scale: 1.02,
    transition: { duration: 0.2 },
  },
}

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: {
      staggerChildren: 0.1,
      delayChildren: 0.1,
    },
  },
}

export default function Home() {
  const [city, setCity] = useState('Delhi')
  const [persona, setPersona] = useState('Athlete')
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
    <>
      <AnimatedBackground />
      <main className="min-h-screen p-4 md:p-6 lg:p-8 relative z-10">
        <div className="max-w-7xl mx-auto">
          {/* Animated Header */}
          <motion.div
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <Header
              city={city}
              onCityChange={setCity}
              persona={persona}
              onPersonaChange={setPersona}
            />
          </motion.div>

          {loading ? (
            <LoadingState />
          ) : (
            <motion.div
              variants={containerVariants}
              initial="hidden"
              animate="visible"
              className="space-y-4"
            >
              {/* Row 1: Main Bento Layout */}
              <div className="flex flex-col lg:flex-row gap-4">

                {/* Left Column: AQI Hero */}
                <motion.div
                  className="w-full lg:w-1/3 flex-shrink-0"
                  variants={cardVariants}
                  custom={0.1}
                  initial="hidden"
                  animate="visible"
                  whileHover="hover"
                >
                  <div className="h-full min-h-[350px]">
                    <AQIHeroCard data={data} />
                  </div>
                </motion.div>

                {/* Right Column: Greeting + Tips + Radial */}
                <div className="flex-1 space-y-4">
                  {/* Top Row */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <motion.div
                      variants={cardVariants}
                      custom={0.2}
                      initial="hidden"
                      animate="visible"
                      whileHover="hover"
                    >
                      <PersonalizedGreeting persona={persona} data={data} />
                    </motion.div>

                    <motion.div
                      variants={cardVariants}
                      custom={0.3}
                      initial="hidden"
                      animate="visible"
                      whileHover="hover"
                    >
                      <PersonaTips persona={persona} data={data} />
                    </motion.div>
                  </div>

                  {/* Bottom Row */}
                  <motion.div
                    variants={cardVariants}
                    custom={0.4}
                    initial="hidden"
                    animate="visible"
                    whileHover="hover"
                  >
                    <PollutantRadial data={data} />
                  </motion.div>
                </div>
              </div>

              {/* Row 2: Full-width Forecast Chart */}
              <motion.div
                variants={cardVariants}
                custom={0.45}
                initial="hidden"
                animate="visible"
                whileHover="hover"
              >
                <ForecastChart data={data} />
              </motion.div>

              {/* Row 3: Full-width Map */}
              <motion.div
                variants={cardVariants}
                custom={0.5}
                initial="hidden"
                animate="visible"
                whileHover={{ scale: 1.01, transition: { duration: 0.3 } }}
              >
                <PollutionMap city={city} data={data} />
              </motion.div>
            </motion.div>
          )}
        </div>
      </main>
    </>
  )
}

function LoadingState() {
  return (
    <div className="flex flex-col items-center justify-center h-96 gap-4">
      <motion.div
        animate={{ rotate: 360 }}
        transition={{ duration: 1.5, repeat: Infinity, ease: 'linear' }}
        className="w-16 h-16 rounded-full border-4 border-primary-400/30 border-t-primary-400"
      />
      <motion.p
        animate={{ opacity: [0.5, 1, 0.5] }}
        transition={{ duration: 1.5, repeat: Infinity }}
        className="text-white/50 text-sm"
      >
        Loading air quality data...
      </motion.p>
    </div>
  )
}

