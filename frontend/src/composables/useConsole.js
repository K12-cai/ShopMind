import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import {
  addKnowledge,
  backendMeta,
  createInitialSettings,
  reloadSkills,
  requestChat,
  requestHealth,
  requestKnowledgeStats,
  requestMonitor,
  requestSearch,
  requestToolTrace,
  requestSkills,
  runEvaluation as requestEvaluation,
  saveSettings,
  uploadKnowledge
} from '../api/client'
import { parseEvaluationInput } from '../api/evaluation'

export function useConsole() {
  const settings = reactive(createInitialSettings())
  const activeView = ref('chat')
  const messages = ref([])
  const draft = ref('')
  const busy = ref(false)
  const healthOk = ref(false)
  const healthLabel = ref('未检查')
  const statusText = ref('')
  const knowledgeCount = ref('-')
  const searchQuery = ref('')
  const searchResults = ref([])
  const docTitle = ref('')
  const docContent = ref('')
  const messageList = ref(null)
  const sidebarRef = ref(null)
  const monitorData = ref({ agent_stats: {}, tool_stats: {}, active_alerts: [], suggestions: [] })
  const skillsData = ref({ count: 0, skills: [], errors: [] })
  const lastResponse = ref(null)
  const lastTrace = ref(null)
  const evalData = ref(null)
  const evaluationInput = ref('')
  const evaluationError = ref('')
  const toast = ref('')
  let toastTimer
  let messageSequence = 0
  let sidebarObserver

  const currentBackend = computed(() => backendMeta(settings))
  const docsUrl = computed(() => `${currentBackend.value.baseUrl}/docs`)
  const userInitial = computed(() => (settings.userId || 'U').slice(0, 1).toUpperCase())
  const activeAlerts = computed(() => monitorData.value.active_alerts || [])
  const agentCount = computed(() => Object.keys(monitorData.value.agent_stats || {}).length)
  const totalRequests = computed(() => Object.values(monitorData.value.agent_stats || {}).reduce((sum, item) => sum + Number(item.total || 0), 0))

  watch(() => settings.conversationId, persist)
  watch(activeView, async () => {
    await nextTick()
    window.scrollTo({ top: 0, behavior: 'instant' })
    document.getElementById('workspace')?.focus({ preventScroll: true })
    sidebarObserver?.disconnect()
    if (sidebarRef.value) sidebarObserver?.observe(sidebarRef.value)
    updateSidebarHeight()
  })
  onMounted(() => {
    refreshConsole()
    updateSidebarHeight()
    if (typeof ResizeObserver !== 'undefined') {
      sidebarObserver = new ResizeObserver(updateSidebarHeight)
      if (sidebarRef.value) sidebarObserver.observe(sidebarRef.value)
    }
    window.addEventListener('resize', updateSidebarHeight)
  })

  onBeforeUnmount(() => {
    clearTimeout(toastTimer)
    sidebarObserver?.disconnect?.()
    window.removeEventListener('resize', updateSidebarHeight)
  })

  function persist() { saveSettings(settings) }

  function updateSidebarHeight() {
    const sidebar = sidebarRef.value
    if (!sidebar) return
    const rect = sidebar.getBoundingClientRect()
    const height = Math.max(320, Math.floor(rect.height))
    sidebar.style.setProperty('--sidebar-height', `${height}px`)
  }


  async function refreshConsole() {
    await Promise.allSettled([checkHealth(), loadStats(), loadMonitor(), loadSkills()])
  }

  async function checkHealth() {
    try {
      const data = await requestHealth(settings)
      healthOk.value = data.status === 'ok'
      healthLabel.value = data.status || 'ok'
      statusText.value = JSON.stringify(data, null, 2)
    } catch (error) {
      healthOk.value = false
      healthLabel.value = '不可用'
      statusText.value = error.message

    }
  }

  async function loadStats() {
    try {
      const data = await requestKnowledgeStats(settings)
      knowledgeCount.value = data.total_chunks ?? data.totalChunks ?? '-'
    } catch {
      knowledgeCount.value = '-'
    }
  }

  async function loadMonitor() {
    try {
      monitorData.value = await requestMonitor(settings)
    } catch {
      monitorData.value = { agent_stats: {}, tool_stats: {}, active_alerts: [], suggestions: [] }
    }
  }

  async function loadSkills() {
    try {
      skillsData.value = await requestSkills(settings)
    } catch {
      skillsData.value = { count: 0, skills: [], errors: [] }
    }
  }

  async function reloadSkillSet() {
    busy.value = true
    try {
      skillsData.value = await reloadSkills(settings)
      showToast('Skills 已重新加载')
    } catch (error) {
      statusText.value = error.message
      showToast('Skills 加载失败')
    } finally { busy.value = false }
  }

  async function sendMessage() {
    const content = draft.value.trim()
    if (!content || busy.value) return
    messages.value.push({ id: createMessageId(), role: 'user', content })
    draft.value = ''
    busy.value = true
    try {
      const response = await requestChat(settings, content)
      if (response.conversationId && !settings.conversationId) {
        settings.conversationId = response.conversationId
        persist()
      }
      lastResponse.value = response
      lastTrace.value = await loadToolTrace(response.requestId)
      const meta = [response.intent, response.primaryAgent || response.agentType, response.knowledgeUsed ? 'RAG' : '', response.escalated ? '转人工' : ''].filter(Boolean).join(' · ')
      messages.value.push({ id: createMessageId(), role: 'assistant', content: response.response, meta, trace: lastTrace.value?.trace || null })
      await loadMonitor()
    } catch (error) {
      messages.value.push({ id: createMessageId(), role: 'assistant', content: error.message, meta: '请求失败' })
    } finally {
      busy.value = false
      await nextTick()
      messageList.value?.scrollTo({
        top: messageList.value.scrollHeight,
        behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'
      })
    }
  }

  function usePrompt(prompt) { draft.value = prompt }

  function clearConversation() {
    messages.value = []
    lastResponse.value = null
    lastTrace.value = null
    settings.conversationId = ''
    persist()
  }

  async function searchKnowledge() {
    busy.value = true
    try {
      const data = await requestSearch(settings, searchQuery.value, 5)
      searchResults.value = data.results || []
      showToast(`检索完成，返回 ${searchResults.value.length} 条结果`)
    } catch (error) {
      statusText.value = error.message
      showToast('检索失败，请检查连接')
    } finally { busy.value = false }
  }

  async function submitKnowledge() {
    busy.value = true
    try {
      const data = await addKnowledge(settings, [{ title: docTitle.value.trim(), content: docContent.value.trim() }])
      statusText.value = JSON.stringify(data, null, 2)
      await loadStats()
      showToast('文档已添加')
    } catch (error) {
      statusText.value = error.message
      showToast('文档导入失败')
    } finally { busy.value = false }
  }

  async function handleUpload(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    busy.value = true
    try {
      const data = await uploadKnowledge(settings, file)
      statusText.value = JSON.stringify(data, null, 2)
      await loadStats()
      showToast(`${file.name} 导入成功`)
    } catch (error) {
      statusText.value = error.message
      showToast('文件导入失败')
    } finally { busy.value = false }
  }

  async function runEvaluation() {
    evaluationError.value = ''
    let body
    try {
      body = parseEvaluationInput(evaluationInput.value)
    } catch (error) {
      evaluationError.value = error.message
      return
    }
    busy.value = true
    try {
      evalData.value = await requestEvaluation(settings, body)
      showToast('评测完成')
    } catch (error) {
      evaluationError.value = error.message
      showToast('评测运行失败')
    } finally { busy.value = false }
  }

  async function importEvaluation(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    try {
      const text = await file.text()
      parseEvaluationInput(text)
      evaluationInput.value = text
      evaluationError.value = ''
    } catch (error) {
      evaluationError.value = error.message
    }
  }

  async function loadToolTrace(requestId) {
    try {
      return await requestToolTrace(settings, requestId)
    } catch {
      return null
    }
  }

  function formatPercent(value) {
    const number = Number(value || 0)
    return `${(number <= 1 ? number * 100 : number).toFixed(1)}%`
  }

  function formatJson(value) {
    try {
      return JSON.stringify(value ?? {}, null, 2)
    } catch {
      return String(value ?? '')
    }
  }

  function createMessageId() {
    messageSequence += 1
    return `message-${Date.now()}-${messageSequence}`
  }

  function showToast(message) {
    toast.value = message
    clearTimeout(toastTimer)
    toastTimer = setTimeout(() => { toast.value = '' }, 2600)
  }
  return {
    settings,
    activeView,
    messages,
    draft,
    busy,
    healthOk,
    healthLabel,
    statusText,
    knowledgeCount,
    searchQuery,
    searchResults,
    docTitle,
    docContent,
    messageList,
    sidebarRef,
    monitorData,
    skillsData,
    lastResponse,
    lastTrace,
    evalData,
    evaluationInput,
    evaluationError,
    toast,
    currentBackend,
    docsUrl,
    userInitial,
    activeAlerts,
    agentCount,
    totalRequests,
    persist,
    updateSidebarHeight,
    refreshConsole,
    checkHealth,
    loadStats,
    loadMonitor,
    loadSkills,
    reloadSkillSet,
    sendMessage,
    usePrompt,
    clearConversation,
    searchKnowledge,
    submitKnowledge,
    handleUpload,
    runEvaluation,
    importEvaluation,
    loadToolTrace,
    formatPercent,
    formatJson,
    createMessageId,
    showToast
  }
}
