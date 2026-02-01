'use client'

import { motion } from 'framer-motion'
import { useEffect, useRef, useState } from 'react'

interface PollutionMapProps {
  city: string
  data: any
}

interface Sensor {
  name: string
  pm25: number
  lat: number
  lon: number
}

const cityCoords: Record<string, [number, number]> = {
  'Delhi': [28.6139, 77.2090],
  'Mumbai': [19.0760, 72.8777],
  'Bangalore': [12.9716, 77.5946],
  'Chennai': [13.0827, 80.2707],
  'Kolkata': [22.5726, 88.3639],
  'Beijing': [39.9042, 116.4074],
  'Shanghai': [31.2304, 121.4737],
  'Los Angeles': [34.0522, -118.2437],
  'New York': [40.7128, -74.0060],
  'London': [51.5074, -0.1278],
  'Paris': [48.8566, 2.3522],
  'Tokyo': [35.6762, 139.6503],
  'Sydney': [-33.8688, 151.2093],
  'Dubai': [25.2048, 55.2708],
  'Singapore': [1.3521, 103.8198],
}

export default function PollutionMap({ city, data }: PollutionMapProps) {
  const mapRef = useRef<HTMLDivElement>(null)
  const mapInstanceRef = useRef<any>(null)
  const [mapLoaded, setMapLoaded] = useState(false)

  const sensors: Sensor[] = data?.sensors || [
    { name: 'Home', pm25: 42, lat: 28.62, lon: 77.20 },
    { name: 'Downtown Park', pm25: 48, lat: 28.60, lon: 77.24 },
  ]

  const getColor = (pm25: number) => {
    if (pm25 <= 50) return '#10b981'
    if (pm25 <= 100) return '#f59e0b'
    if (pm25 <= 150) return '#f97316'
    return '#ef4444'
  }

  const getStatus = (pm25: number) => {
    if (pm25 <= 50) return ''
    if (pm25 <= 100) return '(Moderate)'
    if (pm25 <= 150) return '(Unhealthy)'
    return '(Hazardous)'
  }

  useEffect(() => {
    if (!mapRef.current || mapInstanceRef.current) return

    const loadMap = async () => {
      try {
        const L = (await import('leaflet')).default
        require('leaflet/dist/leaflet.css')

        const [lat, lng] = cityCoords[city] || cityCoords['Delhi']

        const map = L.map(mapRef.current!, {
          center: [lat, lng],
          zoom: 13,
          zoomControl: false,
          attributionControl: false,
        })
        mapInstanceRef.current = map

        // Dark transparent map - allows background to show through
        L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png', {
          maxZoom: 19,
          opacity: 0.6,
        }).addTo(map)

        // Add styled pin markers matching the design
        sensors.forEach((sensor: Sensor) => {
          const color = getColor(sensor.pm25)
          const status = getStatus(sensor.pm25)

          // Teardrop pin marker with glow
          const pinIcon = L.divIcon({
            className: '',
            html: `
              <div style="position: relative; width: 32px; height: 44px; filter: drop-shadow(0 0 8px ${color}) drop-shadow(0 4px 8px rgba(0,0,0,0.5));">
                <svg viewBox="0 0 24 36" style="width: 32px; height: 44px;">
                  <defs>
                    <linearGradient id="pinGrad${sensor.pm25}" x1="0%" y1="0%" x2="100%" y2="100%">
                      <stop offset="0%" style="stop-color:${color};stop-opacity:1" />
                      <stop offset="100%" style="stop-color:${color}99;stop-opacity:1" />
                    </linearGradient>
                  </defs>
                  <path d="M12 0C5.4 0 0 5.4 0 12c0 9 12 24 12 24s12-15 12-24c0-6.6-5.4-12-12-12z" 
                        fill="url(#pinGrad${sensor.pm25})" />
                  <circle cx="12" cy="11" r="4" fill="white" opacity="0.95"/>
                </svg>
              </div>
            `,
            iconSize: [32, 44],
            iconAnchor: [16, 44],
          })

          L.marker([sensor.lat, sensor.lon], { icon: pinIcon }).addTo(map)

          // Glassmorphic floating label below pin
          const labelIcon = L.divIcon({
            className: '',
            html: `
              <div style="
                background: linear-gradient(135deg, rgba(20,30,50,0.95) 0%, rgba(30,45,70,0.9) 100%);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                padding: 10px 16px;
                border-radius: 12px;
                font-weight: 600;
                font-size: 12px;
                color: white;
                box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 1px rgba(255,255,255,0.1);
                white-space: nowrap;
                font-family: system-ui, -apple-system, sans-serif;
                text-align: center;
                line-height: 1.4;
              ">
                <div style="color: ${color}; font-weight: 700; margin-bottom: 2px;">${sensor.name}:</div>
                <div>
                  <span style="font-size: 14px; font-weight: 700;">${sensor.pm25} AQI</span>
                  ${status ? `<span style="font-size: 10px; color: rgba(255,255,255,0.6); margin-left: 4px;">${status}</span>` : ''}
                </div>
              </div>
            `,
            iconSize: [160, 60],
            iconAnchor: [80, -8],
          })

          L.marker([sensor.lat, sensor.lon], { icon: labelIcon }).addTo(map)
        })

        setMapLoaded(true)
      } catch (error) {
        console.error('Map error:', error)
      }
    }

    loadMap()

    return () => {
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove()
        mapInstanceRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    if (mapInstanceRef.current && cityCoords[city]) {
      mapInstanceRef.current.setView(cityCoords[city], 13)
    }
  }, [city])

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.5 }}
      className="relative mt-4"
    >
      {/* 3D Perspective Wrapper */}
      <div
        style={{
          perspective: '800px',
          perspectiveOrigin: 'center bottom',
        }}
      >
        <div
          className="relative overflow-hidden"
          style={{
            transform: 'rotateX(15deg)',
            transformOrigin: 'center bottom',
            borderRadius: '20px',
            background: 'linear-gradient(135deg, rgba(10,15,26,0.5) 0%, rgba(20,30,50,0.3) 100%)',
            boxShadow: `
              0 -5px 40px rgba(34, 211, 238, 0.15),
              0 40px 80px -20px rgba(0, 0, 0, 0.8),
              0 0 0 1px rgba(34, 211, 238, 0.2)
            `,
          }}
        >
          {/* Top cyan glow edge */}
          <div
            className="absolute top-0 left-0 right-0 h-1 z-20"
            style={{
              background: 'linear-gradient(90deg, transparent 10%, rgba(34, 211, 238, 0.8) 50%, transparent 90%)',
              boxShadow: '0 0 30px rgba(34, 211, 238, 0.6)',
            }}
          />

          {/* Map container with transparent background */}
          <div
            ref={mapRef}
            className="h-64 md:h-72 w-full"
            style={{
              background: 'transparent',
            }}
          >
            {!mapLoaded && (
              <div className="absolute inset-0 flex items-center justify-center z-10" style={{ background: 'rgba(10,15,26,0.5)' }}>
                <motion.div
                  animate={{ rotate: 360 }}
                  transition={{ duration: 1, repeat: Infinity, ease: 'linear' }}
                  className="w-8 h-8 border-2 border-primary-400 border-t-transparent rounded-full"
                />
              </div>
            )}
          </div>
        </div>
      </div>
    </motion.div>
  )
}
