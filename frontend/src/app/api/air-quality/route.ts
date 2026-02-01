import { NextResponse } from 'next/server'

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url)
  const city = searchParams.get('city') || 'Delhi'

  try {
    // Try OpenAQ v3 API
    const response = await fetch(
      `https://api.openaq.org/v3/locations?city=${encodeURIComponent(city)}&limit=10&order_by=lastUpdated&sort_order=desc`,
      { headers: { 'Accept': 'application/json' } }
    )
    
    const openaqData = await response.json()
    console.log('OpenAQ v3 Response:', JSON.stringify(openaqData, null, 2))
    
    let pm25 = null
    let pm10 = null
    let no2 = null
    let so2 = null
    let co = null
    let o3 = null
    let isRealData = false
    
    if (openaqData.results && openaqData.results.length > 0) {
      // Get the most recent location with data
      for (const location of openaqData.results) {
        if (location.parameters) {
          for (const param of location.parameters) {
            if (param.parameter === 'pm25' && param.lastValue) {
              pm25 = param.lastValue
              isRealData = true
            }
            if (param.parameter === 'pm10' && param.lastValue) pm10 = param.lastValue
            if (param.parameter === 'no2' && param.lastValue) no2 = param.lastValue
            if (param.parameter === 'so2' && param.lastValue) so2 = param.lastValue
            if (param.parameter === 'co' && param.lastValue) co = param.lastValue
            if (param.parameter === 'o3' && param.lastValue) o3 = param.lastValue
          }
          if (pm25) break
        }
      }
    }
    
    // Fallback values if no real data
    pm25 = pm25 || 45
    pm10 = pm10 || 80
    no2 = no2 || 30
    so2 = so2 || 10
    co = co || 0.5
    o3 = o3 || 25
    
    const aqi = Math.round(pm25 * 2.5)
    const status = aqi > 150 ? 'Unhealthy' : aqi > 100 ? 'Moderate' : 'Good'
    
    const data = {
      current: pm25,
      forecast6h: Math.round(pm25 * 1.1),
      aqi: status,
      avg24h: Math.round(pm25 * 0.9),
      pm25,
      pm10,
      no2,
      so2,
      co,
      o3,
      forecast: [
        { time: 'Now', pm25, forecast: null },
        { time: '+1h', pm25: null, forecast: Math.round(pm25 * 1.04) },
        { time: '+2h', pm25: null, forecast: Math.round(pm25 * 1.09) },
        { time: '+3h', pm25: null, forecast: Math.round(pm25 * 1.13) },
        { time: '+4h', pm25: null, forecast: Math.round(pm25 * 1.11) },
        { time: '+5h', pm25: null, forecast: Math.round(pm25 * 1.07) },
        { time: '+6h', pm25: null, forecast: Math.round(pm25 * 1.03) },
      ],
      explanations: {
        aqi: `Air quality is ${status.toLowerCase()}${isRealData ? ' (real-time OpenAQ data)' : ' (estimated)'}`,
        pm25: `PM2.5 level is ${pm25.toFixed(1)} µg/m³`,
      },
      recommendations: [
        aqi > 150 ? 'Avoid outdoor activities' : 'Outdoor activities are safe',
        'Monitor air quality regularly',
      ],
    }
    
    return NextResponse.json(data)
  } catch (error: any) {
    console.error('API Error:', error.message)
    return NextResponse.json({ error: error.message }, { status: 500 })
  }
}
