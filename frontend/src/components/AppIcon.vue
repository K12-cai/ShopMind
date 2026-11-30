<template>
  <svg class="app-icon" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">
    <path v-for="(path, index) in paths[name] || paths.chat" :key="index" :d="path" />
  </svg>
</template>
<script setup>
defineProps({ name: { type: String, default: 'chat' } })
const paths = {
  shop: ['M5 8h14l1 12H4L5 8Z', 'M8 8V6a4 4 0 0 1 8 0v2', 'M9 13h6M9 16h4'],
  chat: ['M20 11.5a8 8 0 0 1-8 8H5l-3 2v-10a9 9 0 0 1 18 0Z', 'M7 10h9M7 14h6'],
  book: ['M12 5v16', 'M12 5C8 2 3 3 3 3v16s5-1 9 2c4-3 9-2 9-2V3s-5-1-9 2Z'],
  evaluate: ['M9 4H5v17h14V4h-4', 'M9 2h6v5H9Z', 'm8 12 2 2 5-5M8 18h8'],
  skills: ['m12 2 8 5v10l-8 5-8-5V7l8-5Z', 'm4 7 8 5 8-5M12 12v10'],
  monitor: ['M3 3v17h18', 'm6 13 4-5 4 7 6-10'],
  arrow: ['M4 12h15m-5-5 5 5-5 5'],
  send: ['m21 3-7 18-4-8-8-4 19-6Z', 'm10 13 6-6'],
  plus: ['M12 5v14M5 12h14'],
  refresh: ['M20 7V3l-3 3a8 8 0 1 0 2 11', 'M20 3h-5'],
  search: ['M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Z', 'm15 15 6 6'],
  upload: ['M12 16V3m-5 5 5-5 5 5', 'M4 14v7h16v-7'],
  document: ['M14 2H5v20h14V7l-5-5Z', 'M14 2v6h5M8 12h8M8 16h6'],
  external: ['M14 3h7v7m0-7-11 11', 'M10 3H3v18h18v-7'],
  settings: ['M4 7h16M4 17h16', 'M8 4v6M16 14v6'],
  shield: ['m12 2 9 4v6c0 5-9 10-9 10S3 17 3 12V6l9-4Z', 'm8 12 3 3 5-6'],
  truck: ['M2 5h12v12H2Z', 'M14 9h4l4 5v3h-8M5 17v3h3v-3M17 17v3h3v-3'],
  receipt: ['M5 2h14v20l-3-2-4 2-4-2-3 2V2Z', 'M8 7h8M8 11h8M8 15h5'],
  tool: ['M14 4a6 6 0 0 0-7 8L2 18l4 4 6-6a6 6 0 0 0 8-7l-4 3-4-4 3-4Z'],
  check: ['m5 12 4 4L19 6'],
  chevron: ['m9 5 7 7-7 7'],
}
</script>
