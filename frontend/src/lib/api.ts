export async function fetchAirQualityData(city: string, persona: string) {
  const response = await fetch(`http://localhost:8000/api/forecast?city=${city}&persona=${persona}`)
  if (!response.ok) throw new Error('Failed to fetch data')
  return response.json()
}
