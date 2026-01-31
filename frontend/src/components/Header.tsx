'use client'

import { motion } from 'framer-motion'
import { Wind, MapPin, User } from 'lucide-react'

interface HeaderProps {
  city: string
  onCityChange: (city: string) => void
  persona: string
  onPersonaChange: (persona: string) => void
}

const cities = ['Delhi', 'Mumbai', 'Bangalore', 'Chennai', 'Kolkata', 'Beijing', 'Shanghai', 'Los Angeles', 'New York', 'London', 'Paris', 'Tokyo', 'Sydney', 'Dubai', 'Singapore']
const personas = ['General Public', 'Athlete', 'Elderly', 'Children', 'Respiratory Condition']

export default function Header({ city, onCityChange, persona, onPersonaChange }: HeaderProps) {
  return (
    <motion.header
      initial={{ opacity: 0, y: -20 }}
      animate={{ opacity: 1, y: 0 }}
      className="glass rounded-3xl p-6 md:p-8"
    >
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <motion.div
            animate={{ rotate: [0, 360] }}
            transition={{ duration: 20, repeat: Infinity, ease: 'linear' }}
            className="w-12 h-12 bg-gradient-to-br from-primary to-secondary rounded-2xl flex items-center justify-center"
          >
            <Wind className="w-6 h-6 text-white" />
          </motion.div>
          <div>
            <h1 className="text-3xl md:text-4xl font-bold bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent">
              AeroGuard
            </h1>
            <p className="text-sm text-slate-600">AI-Powered Air Quality Forecaster</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <MapPin className="w-5 h-5 text-primary" />
            <select
              value={city}
              onChange={(e) => onCityChange(e.target.value)}
              className="glass px-4 py-2 rounded-xl font-medium focus:outline-none focus:ring-2 focus:ring-primary"
            >
              {cities.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <User className="w-5 h-5 text-secondary" />
            <select
              value={persona}
              onChange={(e) => onPersonaChange(e.target.value)}
              className="glass px-4 py-2 rounded-xl font-medium focus:outline-none focus:ring-2 focus:ring-secondary"
            >
              {personas.map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </div>
        </div>
      </div>
    </motion.header>
  )
}
