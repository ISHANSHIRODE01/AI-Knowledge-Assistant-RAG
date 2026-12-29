import React, { useState, useRef, useEffect } from 'react';
import ChatMessage from './ChatMessage';
import InputBox from './InputBox';
import SourcePanel from './SourcePanel';
import { streamAPI } from '../services/api';

const examples = [
    'How do DPR and ColBERT represent passages differently?',
    'What does bidirectional pretraining mean in BERT?',
    'Where does RAG get knowledge outside its model weights?',
    'How does RAGAS calculate faithfulness from individual statements?',
];

const ChatWindow = ({ docs, passages }) => {
    const [messages, setMessages] = useState([]);
    const [paperSearch, setPaperSearch] = useState('');
    const [input, setInput] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [isStreaming, setIsStreaming] = useState(false);
    const messagesEndRef = useRef(null);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    };

    useEffect(() => {
        if (messages.length) scrollToBottom();
    }, [messages]);

    const sendQuestion = async (question) => {
        const userMsg = question.trim();
        if (!userMsg || isStreaming) return;
        setInput('');
        const responseIndex = messages.length + 1;
        setMessages(prev => [...prev, { role: 'user', content: userMsg },
            { role: 'assistant', content: '', citations: [] }]);
        setIsLoading(true);
        setIsStreaming(true);

        const historyForAPI = messages.slice(-4).map(({ role, content }) => ({ role, content }));
        const updateResponse = (update) => {
            setMessages(prev => prev.map((message, index) =>
                index === responseIndex ? { ...message, ...update(message) } : message
            ));
        };

        try {
            await streamAPI(
                userMsg,
                historyForAPI,
                ({ chunk, citations }) => {
                    setIsLoading(false);
                    updateResponse(message => ({
                        content: message.content + chunk,
                        citations: [...new Map([...message.citations, ...citations]
                            .map(citation => [citation.id, citation])).values()],
                    }));
                },
                ({ final, citations }) => updateResponse(() => ({ content: final, citations }))
            );
        } catch (error) {
            updateResponse(() => ({ content: error.message, citations: [] }));
        } finally {
            setIsLoading(false);
            setIsStreaming(false);
        }
    };

    const handleSend = (event) => {
        event.preventDefault();
        void sendQuestion(input);
    };

    const papers = [...new Map(docs.filter(doc => doc.pdf_url)
        .map(doc => [doc.pdf_url, doc])).values()];
    const matchingPapers = papers.filter(paper =>
        `${paper.title} ${paper.source}`.toLowerCase().includes(paperSearch.trim().toLowerCase())
    );
    const latestCitations = [...messages].reverse().find(message => message.role === 'assistant')?.citations || [];

    return (
        <div className="flex h-full bg-white dark:bg-gray-900 overflow-hidden transition-colors rounded-xl shadow-xl border border-gray-200 dark:border-gray-700">
            {/* Center Panel (Chat + Input Box) */}
            <div className="flex flex-col flex-1 min-w-0 relative">
                {/* Header */}
                <div className="bg-white dark:bg-gray-800 border-b border-gray-200 dark:border-gray-700 px-6 py-4 flex items-center justify-between shadow-xs z-10 transition-colors">
                    <h1 className="text-lg font-bold text-gray-800 dark:text-gray-100">AI Knowledge Assistant</h1>
                </div>

                {/* Chat Area */}
                <div className="flex-1 overflow-y-auto p-4 md:p-6 bg-gray-50/50 dark:bg-gray-900/50">
                    <div className="max-w-4xl mx-auto space-y-1">
                        {messages.length === 0 && (
                            <section aria-labelledby="welcome-heading" className="mx-auto max-w-2xl py-6 sm:py-10 text-gray-900 dark:text-gray-100">
                                <h2 id="welcome-heading" className="text-2xl sm:text-3xl font-bold">Explore AI research with sources</h2>
                                <p className="mt-3 leading-relaxed text-sm sm:text-base text-gray-600 dark:text-gray-300">
                                    Search arXiv abstracts and selected full papers on retrieval and RAG. Ask about a concept, compare methods, or look up how a paper evaluated its system.
                                    If the indexed sources do not cover your question, the assistant will say so.
                                </p>

                                <details className="mt-6 rounded-lg border border-gray-300 dark:border-gray-600 p-4 text-sm">
                                    <summary className="cursor-pointer font-semibold">What is in the dataset?</summary>
                                    <p className="mt-3 leading-relaxed text-gray-600 dark:text-gray-300">
                                        The library includes arXiv abstracts, curated notes, and 25 licensed ACL Anthology papers indexed page by page. Use full-text sources for methods and evaluation details. For other papers, the assistant can answer from the abstract or notes.
                                    </p>
                                    {passages !== null && (
                                        <p className="mt-2 text-gray-600 dark:text-gray-300">
                                            Current index: {passages.toLocaleString()} passages. Browse {papers.length.toLocaleString()} versioned paper PDFs below.
                                        </p>
                                    )}
                                    {papers.length > 0 && (
                                        <div className="mt-4">
                                            <label htmlFor="paper-search" className="block font-medium">Find a paper</label>
                                            <input id="paper-search" value={paperSearch} onChange={event => setPaperSearch(event.target.value)}
                                                placeholder="Search titles or paper IDs"
                                                className="mt-1 w-full rounded-md border border-gray-300 dark:border-gray-600 px-3 py-2 bg-white dark:bg-gray-800" />
                                            <ul className="mt-3 space-y-2">
                                                {matchingPapers.slice(0, 10).map(paper => (
                                                    <li key={paper.pdf_url}>
                                                        <a className="text-indigo-700 dark:text-indigo-300 underline"
                                                            href={paper.pdf_url} target="_blank" rel="noopener noreferrer">
                                                            {paper.title} (PDF)
                                                        </a>
                                                    </li>
                                                ))}
                                            </ul>
                                            {!matchingPapers.length && <p className="mt-2">No matching papers.</p>}
                                            {matchingPapers.length > 10 && (
                                                <p className="mt-2 text-gray-600 dark:text-gray-300">Showing 10 of {matchingPapers.length.toLocaleString()} papers. Search to narrow the list.</p>
                                            )}
                                        </div>
                                    )}
                                </details>

                                <p className="mt-4 text-sm text-gray-600 dark:text-gray-300">
                                    Select a numbered citation to inspect the excerpt, then use the PDF link to read the original. Full-text citations open at the supporting page.
                                </p>
                            </section>
                        )}
                        {messages.map((msg, idx) => (
                            <ChatMessage key={idx} message={msg} />
                        ))}
                        {isLoading && (
                            <div role="status" aria-label="Searching the indexed sources" className="flex items-center space-x-2 text-indigo-400 dark:text-indigo-500 p-4">
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce"></div>
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }}></div>
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '0.4s' }}></div>
                            </div>
                        )}
                        <div ref={messagesEndRef} className="h-4" />
                    </div>
                </div>

                <section aria-label="Example questions"
                    className="shrink-0 border-t border-gray-200 bg-white px-4 pb-3 pt-3 dark:border-gray-700 dark:bg-gray-800 sm:px-6">
                    <div className="mx-auto max-w-4xl">
                        <h2 className="mb-2 text-sm font-semibold text-gray-700 dark:text-gray-200">Try a question</h2>
                        <div className="flex gap-2 overflow-x-auto pb-1 sm:grid sm:grid-cols-2">
                            {examples.map(question => (
                                <button key={question} type="button" disabled={isStreaming}
                                    onClick={() => void sendQuestion(question)}
                                    className="w-56 shrink-0 rounded-lg border border-gray-300 px-3 py-2 text-left text-sm text-gray-800 hover:border-indigo-500 focus-visible:outline-indigo-500 disabled:opacity-50 dark:border-gray-600 dark:text-gray-100 sm:w-auto">
                                    {question}
                                </button>
                            ))}
                        </div>
                    </div>
                </section>

                <InputBox 
                    input={input} 
                    setInput={setInput} 
                    handleSend={handleSend} 
                    isStreaming={isStreaming} 
                />
            </div>

            {/* Right Panel (Sources) */}
            <div className="hidden lg:flex h-full border-l border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 transition-colors relative">
                <SourcePanel citations={latestCitations} />
            </div>
        </div>
    );
};

export default ChatWindow;
