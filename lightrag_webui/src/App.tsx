import { lazy, Suspense, useState, useCallback, useEffect, useRef, useMemo, useLayoutEffect } from 'react'
import { useTranslation } from 'react-i18next'
import Button from '@/components/ui/Button'
import ThemeProvider from '@/components/ThemeProvider'
import TabVisibilityProvider from '@/contexts/TabVisibilityProvider'
import ApiKeyAlert from '@/components/ApiKeyAlert'
import StatusIndicator from '@/components/status/StatusIndicator'
import { SiteInfo } from '@/lib/constants'
import { entryHomeHref } from '@/lib/pathPrefix'
import { bindCorpusLink } from '@/lib/corpusLink'
import { useBackendState, useAuthStore } from '@/stores/state'
import { useSettingsStore } from '@/stores/settings'
import { getAuthStatus } from '@/api/lightrag'
import {
  activateLoginIdentityFromToken,
  useIdentityEpochStore
} from '@/lib/loginIdentity'
import {
  markVersionCheckedFromLogin,
  wasVersionCheckedThisPageLoad
} from '@/lib/versionCheckCache'
import SiteHeader from '@/features/SiteHeader'
import { InvalidApiKeyError, RequireApiKeError } from '@/api/lightrag'
import { ZapIcon } from 'lucide-react'

import GraphViewer from '@/features/GraphViewer'
import DocumentManager from '@/features/DocumentManager'
import RetrievalView from '@/features/RetrievalView'
import PromptManager from '@/features/PromptManager'
import BatchWorkbenchSelector from '@/features/batchSettings/BatchWorkbenchSelector'
import BatchWorkbenchContent from '@/features/batchSettings/BatchWorkbenchContent'
import CorpusBatchContent from '@/features/CorpusBatchContent'
import BatchQueryView from '@/features/batchSettings/BatchQueryView'
import { useBatchContext } from '@/stores/batchContext'
import { useGraphStore } from '@/stores/graph'
import { createBatchClient } from '@/api/batchControl'
import { createRetrievalHistoryStore } from '@/stores/retrievalHistory'


const KnowledgeConflictReview = lazy(() => import('@/features/KnowledgeConflictReview'))
const KnowledgeTopicHistory = lazy(() => import('@/features/KnowledgeTopicHistory'))

const BatchRetrievalView = lazy(() => import('@/features/BatchRetrievalView'))

import { Tabs, TabsContent } from '@/components/ui/Tabs'
import ErrorBoundary from '@/components/ErrorBoundary'
import usePageRestoreGeneration from '@/hooks/usePageRestoreGeneration'

function App() {
  const { t } = useTranslation()
  const message = useBackendState.use.message()
  const enableHealthCheck = useSettingsStore.use.enableHealthCheck()
  const storedTab = useSettingsStore.use.currentTab()
  const currentTab = storedTab === 'batch-settings' ? 'documents' : storedTab
  useEffect(() => { if (storedTab === 'batch-settings') useSettingsStore.getState().setCurrentTab('documents') }, [storedTab])
  useEffect(() => {
    const url = new URL(window.location.href)
    const tab = url.searchParams.get('tab')
    if (tab === 'conflicts') {
      url.searchParams.set('tab', 'topics')
      url.searchParams.set('view', 'review')
      window.history.replaceState(window.history.state, '', url)
    }
    if (tab === 'conflicts' || tab === 'topics') {
      useSettingsStore.getState().setCurrentTab(url.searchParams.get('view') === 'review' ? 'conflicts' : 'topics')
    }
  }, [])
  const [apiKeyAlertOpen, setApiKeyAlertOpen] = useState(false)
  const [initializing, setInitializing] = useState(true) // Add initializing state
  // Bumped by the cross-tab identity watch: remounting the retrieval view
  // drops the live session state that belonged to the previous identity.
  const identityEpoch = useIdentityEpochStore((s) => s.epoch)
  const batch = useBatchContext((state) => state.batch)
  const batchEpoch = useBatchContext((state) => state.epoch)
  const apiKey = useSettingsStore.use.apiKey()
  const username = useAuthStore((state) => state.username)
  const batchClient = useMemo(() => createBatchClient(apiKey), [apiKey])
  const batchHistory = useMemo(() => batch ? createRetrievalHistoryStore(`lightrag::batch-history::${encodeURIComponent(username ?? 'guest')}::${batch.id}`) : undefined, [batch, username])
  const viewKey = `${identityEpoch}:${batchEpoch}`
  const priorApiKey = useRef(apiKey)
  useEffect(() => {
    if (priorApiKey.current !== apiKey) { priorApiKey.current = apiKey; useBatchContext.getState().select(null) }
  }, [apiKey])
  useLayoutEffect(() => { useGraphStore.getState().reset() }, [batchEpoch])
  const versionCheckRef = useRef(false); // Prevent duplicate calls in Vite dev mode
  const healthCheckInitializedRef = useRef(false); // Prevent duplicate health checks in Vite dev mode
  const pageRestoreGeneration = usePageRestoreGeneration()

  const handleApiKeyAlertOpenChange = useCallback((open: boolean) => {
    setApiKeyAlertOpen(open)
    if (!open) {
      useBackendState.getState().clear()
    }
  }, [])

  // Track component mount status with useRef
  const isMountedRef = useRef(true);

  // Set up React mount/unmount status tracking. Do not treat beforeunload as
  // an unmount: a BFCache navigation fires it without destroying this React
  // tree, and the restored page would otherwise keep this ref false forever.
  useEffect(() => {
    isMountedRef.current = true;

    return () => {
      isMountedRef.current = false;
    };
  }, []);

  // Health check - can be disabled
  useEffect(() => {
    // Health check function
    const performHealthCheck = async () => {
      try {
        // Only perform health check if component is still mounted
        if (isMountedRef.current) {
          await useBackendState.getState().check();
        }
      } catch (error) {
        console.error('Health check error:', error);
      }
    };

    // Set health check function in the store
    useBackendState.getState().setHealthCheckFunction(performHealthCheck);

    if (!enableHealthCheck || apiKeyAlertOpen) {
      useBackendState.getState().clearHealthCheckTimer();
      // With periodic checks disabled the header still needs to know whether
      // the backend serves /docs. Resolve that capability alone (RFC #3671) —
      // never through `check()`, whose failure path would latch `health: false`
      // and stop the document list polling with no timer left to recover it.
      if (!enableHealthCheck && !apiKeyAlertOpen) {
        useBackendState.getState().probeApiDocsCapability();
      }
      return;
    }

    // On first mount or when enableHealthCheck becomes true and apiKeyAlertOpen is false,
    // perform an immediate health check and start the timer
    if (!healthCheckInitializedRef.current) {
      healthCheckInitializedRef.current = true;
    }

    // Start/reset the health check timer using the store
    useBackendState.getState().resetHealthCheckTimer();

    // Component unmount cleanup
    return () => {
      useBackendState.getState().clearHealthCheckTimer();
    };
  }, [enableHealthCheck, apiKeyAlertOpen, pageRestoreGeneration]);

  // Version check - independent and executed only once
  useEffect(() => {
    const checkVersion = async () => {
      // Prevent duplicate calls in Vite dev mode
      if (versionCheckRef.current) return;
      versionCheckRef.current = true;

      // Skip only the request the login page just made in THIS page load: a
      // reload must reconcile again, since the server's auth mode can have
      // changed under a still-valid stored token (see versionCheckCache).
      if (wasVersionCheckedThisPageLoad()) {
        setInitializing(false); // Skip initialization if already checked
        return;
      }

      try {
        setInitializing(true); // Start initialization

        // Get version info
        const token = localStorage.getItem('LIGHTRAG-API-TOKEN');
        const status = await getAuthStatus();

        // If auth is not configured and a new token is returned, use the new token.
        // A fresh guest activation is an identity transition: clear the previous
        // identity's histories when it differs (same rule as the login page).
        if (!status.auth_configured && status.access_token) {
          activateLoginIdentityFromToken(status.access_token)
          useAuthStore.getState().login(
            status.access_token, // Use the new token
            true, // Guest mode
            status.core_version,
            status.api_version,
            status.webui_title || null,
            status.webui_description || null
          );
        } else if (token && (status.core_version || status.api_version || status.webui_title || status.webui_description)) {
          // Otherwise use the old token (if it exists)
          const isGuestMode = status.auth_mode === 'disabled' || useAuthStore.getState().isGuestMode;
          useAuthStore.getState().login(
            token,
            isGuestMode,
            status.core_version,
            status.api_version,
            status.webui_title || null,
            status.webui_description || null
          );
        }

        // Set flag to indicate version info has been checked
        markVersionCheckedFromLogin();
      } catch (error) {
        console.error('Failed to get version info:', error);
      } finally {
        // Ensure initializing is set to false even if there's an error
        setInitializing(false);
      }
    };

    // Execute version check
    checkVersion();
  }, []); // Empty dependency array ensures it only runs once on mount

  const handleTabChange = useCallback(
    (tab: string) => {
      const url = new URL(window.location.href)
      if (tab === 'conflicts' || tab === 'topics') url.searchParams.set('tab', 'topics')
      else url.searchParams.delete('tab')
      if (tab === 'conflicts') url.searchParams.set('view', 'review')
      else url.searchParams.delete('view')
      if (tab !== 'topics') {
        url.searchParams.delete('case')
        url.searchParams.delete('topic')
      }
      if (tab === 'topics' || tab === 'conflicts') {
        bindCorpusLink(url, useBatchContext.getState().batch?.id ?? '')
      } else url.searchParams.delete('corpusBatch')
      window.history.replaceState(window.history.state, '', url)
      useSettingsStore.getState().setCurrentTab(tab as typeof currentTab)
    },
    []
  )

  // React to backend message changes during render rather than via useEffect
  // (avoids cascading renders flagged by react-hooks/set-state-in-effect)
  const [previousMessage, setPreviousMessage] = useState(message)
  if (message !== previousMessage) {
    setPreviousMessage(message)
    if (message && (message.includes(InvalidApiKeyError) || message.includes(RequireApiKeError))) {
      setApiKeyAlertOpen(true)
    }
  }

  return (
    <ThemeProvider>
      <TabVisibilityProvider>
        {initializing ? (
          // Loading state while initializing with simplified header
          <div className="flex h-screen w-screen flex-col">
            {/* Simplified header during initialization - matches SiteHeader structure */}
            <header className="border-border/40 bg-background/95 supports-[backdrop-filter]:bg-background/60 sticky top-0 z-50 flex h-10 w-full border-b px-4 backdrop-blur">
              <div className="min-w-[200px] w-auto flex items-center">
                {/* Document-relative brand link — resolves to this entry's own
                    root (see SiteHeader / entryHomeHref). */}
                <a href={entryHomeHref(window.location.pathname)} className="flex items-center gap-2">
                  <ZapIcon className="size-4 text-emerald-400" aria-hidden="true" />
                  <span className="font-bold md:inline-block">{SiteInfo.name}</span>
                </a>
              </div>

              {/* Empty middle section to maintain layout */}
              <div className="flex h-10 flex-1 items-center justify-center">
              </div>

              {/* Empty right section to maintain layout */}
              <nav className="w-[200px] flex items-center justify-end">
              </nav>
            </header>

            {/* Loading indicator in content area */}
            <div className="flex flex-1 items-center justify-center">
              <div className="text-center">
                <div className="mb-2 h-8 w-8 animate-spin rounded-full border-4 border-primary border-t-transparent mx-auto"></div>
                <p>Initializing...</p>
              </div>
            </div>
          </div>
        ) : (
          // Main content after initialization
          <main className="flex h-screen w-screen overflow-hidden">
            <Tabs
              value={currentTab === 'conflicts' ? 'topics' : currentTab}
              className="!m-0 flex grow flex-col !p-0 overflow-hidden"
              onValueChange={handleTabChange}
            >
              <SiteHeader />
              <BatchWorkbenchSelector key={identityEpoch} client={batchClient} />
              <div key={viewKey} className="relative grow">
                <BatchWorkbenchContent batch={batch} client={batchClient}>
                  <TabsContent value="documents" className="absolute top-0 right-0 bottom-0 left-0 overflow-auto">
                    <ErrorBoundary>
                      <DocumentManager />
                    </ErrorBoundary>
                  </TabsContent>
                  <TabsContent value="knowledge-graph" className="absolute top-0 right-0 bottom-0 left-0 overflow-hidden">
                    <ErrorBoundary>
                      <GraphViewer />
                    </ErrorBoundary>
                  </TabsContent>
                  <TabsContent value="entity-centers" className="absolute top-0 right-0 bottom-0 left-0 overflow-auto">
                    <ErrorBoundary>
                      <Suspense fallback={<div role="status" className="p-4">…</div>}><BatchRetrievalView key={viewKey} /></Suspense>
                    </ErrorBoundary>
                  </TabsContent>
                  <TabsContent value="retrieval" className="absolute top-0 right-0 bottom-0 left-0 overflow-hidden">
                    <ErrorBoundary>
                      {batch && batchHistory ? <BatchQueryView key={viewKey} client={batchClient} batch={batch.id} identity={username ?? 'guest'} historyStore={batchHistory} active={currentTab === 'retrieval'} /> : <RetrievalView key={viewKey} />}
                    </ErrorBoundary>
                  </TabsContent>
                  <TabsContent value="prompts" className="absolute top-0 right-0 bottom-0 left-0 overflow-hidden">
                    <ErrorBoundary>
                      <PromptManager />
                    </ErrorBoundary>
                  </TabsContent>
                  <TabsContent value="topics" className="absolute inset-0 overflow-auto">
                    <div className="mx-auto max-w-[1440px] space-y-4 p-4 pb-20 md:p-6">
                      <h1 className="text-xl font-semibold">{t('cpt.workspaceTitle')}</h1>
                      <CorpusBatchContent>
                        <div role="group" aria-label={t('cpt.workspaceTitle')} className="flex flex-wrap gap-2">
                          {(['topics', 'conflicts'] as const).map(section => (
                            <Button key={section} size="sm" aria-pressed={currentTab === section}
                              variant={currentTab === section ? 'default' : 'outline'}
                              onClick={() => { if (section !== currentTab) handleTabChange(section) }}>
                              {t(section === 'topics' ? 'cpt.topicSection' : 'cpt.reviewSection')}
                            </Button>
                          ))}
                        </div>
                        <ErrorBoundary>
                          <Suspense fallback={null}>
                            {currentTab === 'topics' && <KnowledgeTopicHistory key={viewKey} />}
                            {currentTab === 'conflicts' && <KnowledgeConflictReview key={viewKey} />}
                          </Suspense>
                        </ErrorBoundary>
                      </CorpusBatchContent>
                    </div>
                  </TabsContent>
                </BatchWorkbenchContent>
              </div>
            </Tabs>
            {enableHealthCheck && <StatusIndicator />}
            <ApiKeyAlert open={apiKeyAlertOpen} onOpenChange={handleApiKeyAlertOpenChange} />
          </main>
        )}
      </TabVisibilityProvider>
    </ThemeProvider>
  )
}

export default App
