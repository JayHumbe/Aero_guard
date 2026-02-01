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
      transition={{ duration: 0.5 }}
      className="flex items-center justify-between mb-6"
    >
      {/* Logo */}
      <div className="flex items-center gap-3">
        <motion.div
          animate={{ rotate: [0, 360] }}
          transition={{ duration: 20, repeat: Infinity, ease: 'linear' }}
          className="w-10 h-10 bg-gradient-to-br from-primary-400 to-secondary-500 rounded-xl flex items-center justify-center shadow-neon-cyan"
        >
          <Wind className="w-5 h-5 text-white" />
        </motion.div>
        <h1 className="text-2xl font-bold gradient-text">
          AeroGuard
        </h1>
      </div>

      {/* Controls */}
      <div className="flex items-center gap-4">
        {/* City Selector */}
        <div className="flex items-center gap-2 glass-card px-4 py-2">
          <MapPin className="w-4 h-4 text-primary-400" />
          <select
            value={city}
            onChange={(e) => onCityChange(e.target.value)}
            className="bg-transparent text-white text-sm font-medium focus:outline-none cursor-pointer"
          >
            {cities.map((c) => (
              <option key={c} value={c} className="bg-navy-900 text-white">{c}</option>
            ))}
          </select>
        </div>

        {/* Persona Selector */}
        <div className="flex items-center gap-2 glass-card px-4 py-2">
          <User className="w-4 h-4 text-secondary-400" />
          <select
            value={persona}
            onChange={(e) => onPersonaChange(e.target.value)}
            className="bg-transparent text-white text-sm font-medium focus:outline-none cursor-pointer"
          >
            {personas.map((p) => (
              <option key={p} value={p} className="bg-navy-900 text-white">{p}</option>
            ))}
          </select>
        </div>
      </div>
    </motion.header>
  )
}
