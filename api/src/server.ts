import { app } from './app.js'

const port = Number(process.env.PORT || 3001)
const server = app.listen(port, '127.0.0.1', () => {
  console.log(`Guess My Drawing API: http://127.0.0.1:${port}`)
})
server.on('error', (error) => {
  console.error('Could not start prediction API:', error.message)
  process.exitCode = 1
})
