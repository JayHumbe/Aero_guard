'use client'

import { motion } from 'framer-motion'
import { useEffect, useRef, useState } from 'react'

interface PollutionMapProps {
  city: string
  data: any
}

interface HeatmapPoint {
  lat: number
  lon: number
  pm25: number
  intensity: number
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
  const [heatmapData, setHeatmapData] = useState<HeatmapPoint[]>([])
  const [showHeatmap, setShowHeatmap] = useState(true)

  const sensors: Sensor[] = data?.sensors || [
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

  useEffect(() => {
    const fetchHeatmap = async () => {
      try {
        const response = await fetch(`http://localhost:8000/api/heatmap?city=${city}&resolution=30`)
        const result = await response.json()
        if (result.heatmap_points && result.heatmap_points.length > 0) {
          setHeatmapData(result.heatmap_points)
        }
      } catch (error) {
        console.error('Heatmap fetch error:', error)
      }
    }
    fetchHeatmap()
  }, [city])

  useEffect(() => {
    if (!mapRef.current || mapInstanceRef.current) return

    const loadMap = async () => {
      try {
        const L = (await import('leaflet')).default
        require('leaflet/dist/leaflet.css')

        const [lat, lng] = cityCoords[city] || cityCoords['Delhi']

        const map = L.map(mapRef.current!, {
          center: [lat, lng],
          zoom: 11,
        })
        mapInstanceRef.current = map

        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
          attribution: '© OpenStreetMap',
          maxZoom: 19,
        }).addTo(map)

        sensors.forEach((sensor: Sensor) => {
          const color = getColor(sensor.pm25)
          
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

          L.marker([sensor.lat, sensor.lon], {
            icon: L.divIcon({
              className: '',
              html: `<div style="background: white; padding: 6px 12px; border-radius: 8px; font-weight: bold; font-size: 12px; color: #1e293b; box-shadow: 0 2px 8px rgba(0,0,0,0.3); border: 2px solid ${color}; white-space: nowrap; margin-top: -50px; margin-left: -50px;">${sensor.name}</div>`,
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
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove()
        mapInstanceRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    if (!mapInstanceRef.current || !mapLoaded) return

    const addHeatmap = async () => {
      try {
        const L = (await import('leaflet')).default
        
        mapInstanceRef.current.eachLayer((layer: any) => {
          if (layer.options && layer.options.isHeatmap) {
            mapInstanceRef.current.removeLayer(layer)
          }
        })
        
        if (showHeatmap && heatmapData.length > 0) {
          heatmapData.forEach(point => {
            const color = point.pm25 <= 50 ? '#10b981' : 
                         point.pm25 <= 100 ? '#f59e0b' : 
                         point.pm25 <= 150 ? '#f97316' : '#ef4444'
            
            L.circleMarker([point.lat, point.lon], {
              radius: 6,
              fillColor: color,
              color: color,
              weight: 0,
              opacity: 0.5,
              fillOpacity: 0.5,
              isHeatmap: true
            } as any).addTo(mapInstanceRef.current)
          })
        }
      } catch (error) {
        console.error('Heatmap error:', error)
      }
    }

    addHeatmap()
  }, [heatmapData, showHeatmap, mapLoaded])

  return (
    <motion.div initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.3 }} className="glass rounded-3xl p-6 md:p-8">
      <div className="flex items-center justify-between mb-6">
        <h2 className="text-2xl font-bold">Pollution Heatmap</h2>
        <button onClick={() => setShowHeatmap(!showHeatmap)} className="px-4 py-2 text-sm font-medium rounded-lg transition-colors" style={{ background: showHeatmap ? '#3b82f6' : '#e5e7eb', color: showHeatmap ? 'white' : '#374151' }}>
          {showHeatmap ? '🧠 Hide' : '🧠 Show'} Spatial Interpolation
        </button>
      </div>
      
      <div ref={mapRef} className="h-80 rounded-2xl overflow-hidden border-2 border-slate-300 bg-slate-100" style={{ position: 'relative' }}>
        {!mapLoaded && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-100">
            <div className="text-slate-600">Loading map...</div>
          </div>
        )}
      </div>

      <div className="mt-6 space-y-3">
        {heatmapData.length > 0 && (
          <div className="p-3 bg-blue-50 rounded-xl border border-blue-200">
            <p className="text-xs font-medium text-blue-900">🗺️ Spatial Interpolation: {heatmapData.length} points (IDW method)</p>
          </div>
        )}
        
        <div className="grid grid-cols-2 gap-3">
        {sensors.map((sensor: Sensor, index: number) => (
          <motion.div key={sensor.name} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.7 + index * 0.1 }} className="flex items-center gap-2 p-3 bg-white rounded-xl border border-slate-200">
            <div className="w-3 h-3 rounded-full" style={{ backgroundColor: getColor(sensor.pm25) }} />
            <div className="flex-1">
              <p className="text-xs font-medium text-slate-900">{sensor.name}</p>
              <p className="text-xs text-slate-600">{sensor.pm25} µg/m³</p>
            </div>
          </motion.div>
        ))}
        </div>
      </div>
    </motion.div>
  )
}
