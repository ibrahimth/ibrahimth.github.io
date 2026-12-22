import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  base: '/',
  plugins: [react()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: path.resolve(__dirname, 'index.html'),
        app: path.resolve(__dirname, 'app/index.html'),
        coe526: path.resolve(__dirname, 'COE526_Data_Privacy/index.html'),
        coe526Foundations: path.resolve(
          __dirname,
          'COE526_Data_Privacy/interactive-01-privacy-foundations-and-terms.html',
        ),
        coe526Laws: path.resolve(
          __dirname,
          'COE526_Data_Privacy/interactive-02-privacy-laws.html',
        ),
        coe526Assessment: path.resolve(
          __dirname,
          'COE526_Data_Privacy/COE526-Interactive-02-Privacy-Assessment-Lab.html',
        ),
        coe526L04: path.resolve(
          __dirname,
          'COE526_Data_Privacy/COE526-L04-Privacy-Design-Interactive.html',
        ),
        coe526L05_I: path.resolve(
          __dirname,
          'COE526_Data_Privacy/COE526-L05-Data-Anonymization-Interactive.html',
        ),
        coe526L05_II: path.resolve(
          __dirname,
          'COE526_Data_Privacy/COE526-L05-Mondrian-Greedy-Partitioning-Lab.html',
        ),
        coe526L06: path.resolve(
          __dirname,
          'COE526_Data_Privacy/Randomized_Response.html',
        ),
        coe526L07: path.resolve(
          __dirname,
          'COE526_Data_Privacy/L07_Differential_Privacy_I_Lab.html',
        ),
        coe526L08: path.resolve(
          __dirname,
          'COE526_Data_Privacy/COE526-L08-L09-Visual-Lab.html',
        ),
        coe526L09: path.resolve(
          __dirname,
          'COE526_Data_Privacy/COE526_Homomorphic_Encryption_lab.html',
        ),
        coe526Backpropagation: path.resolve(
          __dirname,
          'COE526_Data_Privacy/Backpropagation_Interactive_Slides.html',
        ),
        coe526L11: path.resolve(
          __dirname,
          'COE526_Data_Privacy/COE526-L11-ML-LLM-Privacy.html',
        ),
        esdDictionaryPrivacy: path.resolve(
          __dirname,
          'esd-dictionary/privacy-policy.html',
        ),
      },
    },
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, 'src'),
    },
  },
  server: {
    port: 5173,
  },
})
