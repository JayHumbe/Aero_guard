'use client'

import { motion } from 'framer-motion'
import { useEffect, useRef, useState } from 'react'

interface PollutionMapProps {
  city: string
  data: any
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
  const [mapLoaded, setMapLoaded] = useState(false)

  const sensors = data?.sensors || [
    { name: 'North Zone', pm25: 85, lat: 28.7, lon: 77.1 },
    { name: 'Central Zone', pm25: 72, lat: 28.6, lon: 77.2 },
    { name: 'South Zone', pm25: 68, lat: 28.5, lon: 77.2 },
    { name: 'East Zone', pm25: 90, lat: 28.6, lon: 77.3 },
  ]

  const getColor = (pm25: number) => {
    if (pm25 <= 50) return '#10b981'
    if (pm25 <= 100) return '#f59e0b'
    if (pm25 <= 150) return '#f97316'
    return '#ef4444'
  }

  const getGradient = (pm25: number) => {
    if (pm25 <= 50) return { 0.0: '#00e400', 0.5: '#10b981', 1.0: '#059669' }
    if (pm25 <= 100) return { 0.0: '#ffff00', 0.5: '#f59e0b', 1.0: '#d97706' }
    if (pm25 <= 150) return { 0.0: '#ff7e00', 0.5: '#f97316', 1.0: '#ea580c' }
    return { 0.0: '#ff0000', 0.5: '#ef4444', 1.0: '#dc2626' }
  }

  useEffect(() => {
    if (!mapRef.current) return

    let map: any = null

    const loadMap = async () => {
      try {
        const L = (await import('leaflet')).default
        await import('leaflet/dist/leaflet.css')

        const [lat, lng] = cityCoords[city] || cityCoords['Delhi']

        map = L.map(mapRef.current!, {
          center: [lat, lng],
          zoom: 11,
        })

        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
          attribution: '© OpenStreetMap',
          maxZoom: 19,
        }).addTo(map)

        // Add markers with labels
        sensors.forEach((sensor) => {
          const color = getColor(sensor.pm25)
          
          // Circle marker
          L.circleMarker([sensor.lat, sensor.lon], {
            radius: 15,
            fillColor: color,
            color: '#fff',
            weight: 4,
            opacity: 1,
            fillOpacity: 0.9
          })
          .bindPopup(`
            <div style="padding: 12px; font-family: system-ui; text-align: center;">
              <div style="font-weight: bold; margin-bottom: 8px; font-size: 14px;">${sensor.name}</div>
              <div style="font-size: 28px; font-weight: bold; color: ${color};">${sensor.pm25}</div>
              <div style="font-size: 12px; color: #666;">µg/m³</div>
            </div>
          `)
          .addTo(map)

          // Text label
          L.marker([sensor.lat, sensor.lon], {
            icon: L.divIcon({
              className: '',
              html: `<div style="
                background: white;
                padding: 6px 12px;
                border-radius: 8px;
                font-weight: bold;
                font-size: 12px;
                color: #1e293b;
                box-shadow: 0 2px 8px rgba(0,0,0,0.3);
                border: 2px solid ${color};
                white-space: nowrap;
                margin-top: -50px;
                margin-left: -50px;
              ">${sensor.name}</div>`,
              iconSize: [100, 40],
              iconAnchor: [50, 50]
            })
          }).addTo(map)
        })

        setMapLoaded(true)
      } catch (error) {
        console.error('Map error:', error)
      }
    }

    loadMap()

    return () => {
      if (map) {
        map.remove()
      }
    }
  }, [city, sensors])

  return (
    <motion.div
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: 0.3 }}
      className="glass rounded-3xl p-6 md:p-8"
    >
      <h2 className="text-2xl font-bold mb-6">Pollution Heatmap</h2>
      
      <div 
        ref={mapRef} 
        className="h-80 rounded-2xl overflow-hidden border-2 border-slate-300 bg-slate-100"
        style={{ position: 'relative' }}
      >
        {!mapLoaded && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-100">
            <div className="text-slate-600">Loading map...</div>
          </div>
        )}
      </div>

      <div className="mt-6 grid grid-cols-2 gap-3">
        {sensors.map((sensor, index) => (
          <motion.div
            key={sensor.name}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.7 + index * 0.1 }}
            className="flex items-center gap-2 p-3 bg-white rounded-xl border border-slate-200"
          >
            <div 
              className="w-3 h-3 rounded-full" 
              style={{ backgroundColor: getColor(sensor.pm25) }}
            />
            <div className="flex-1">
              <p className="text-xs font-medium text-slate-900">{sensor.name}</p>
              <p className="text-xs text-slate-600">{sensor.pm25} µg/m³</p>
            </div>
          </motion.div>
        ))}
      </div>
    </motion.div>
  )
}
