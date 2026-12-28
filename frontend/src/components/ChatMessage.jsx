import React, { useId, useRef } from 'react';
import CitationCard from './CitationCard';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { User, Sparkles } from 'lucide-react';

const ChatMessage = ({ message }) => {
    const messageId = useId();
    const excerpts = useRef(new Map());
    const citations = message.citations || [];
    const labels = new Map(citations.map((citation, index) => [citation.id, index + 1]));
    const citationText = message.content.replace(/\[(P-[0-9a-f]{12})\]/g, (marker, id) =>
        labels.has(id) ? `[${labels.get(id)}](#${messageId}-${id})` : marker);
    const isUser = message.role === 'user';

    return (
        <div className={`flex w-full ${isUser ? 'justify-end' : 'justify-start'} mb-6`}>
            <div className={`flex max-w-[95%] xl:max-w-[85%] ${isUser ? 'flex-row-reverse' : 'flex-row'}`}>
                {/* Avatar */}
                <div className={`flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center ${
                    isUser ? 'bg-indigo-600 ml-3' : 'bg-emerald-500 mr-3'
                } text-white shadow-sm mt-1`}>
                    {isUser ? <User className="w-5 h-5" /> : <Sparkles className="w-5 h-5" />}
                </div>

                {/* Bubble */}
                <div className={`p-4 rounded-2xl ${
                    isUser 
                        ? 'bg-indigo-600 text-white rounded-tr-sm' 
                        : 'bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 text-gray-800 dark:text-gray-200 rounded-tl-sm shadow-sm'
                }`}>
                    {!isUser ? (
                        <div className="prose prose-sm md:prose-base max-w-none dark:prose-invert prose-p:leading-relaxed prose-pre:bg-gray-50 dark:prose-pre:bg-gray-900 prose-pre:text-gray-800 dark:prose-pre:text-gray-200 prose-a:text-indigo-600 dark:prose-a:text-indigo-400 marker:text-gray-400 break-words">
                            <ReactMarkdown remarkPlugins={[remarkGfm]} components={{
                                a: ({ node, href, children, ...props }) => {
                                    const id = href?.slice(messageId.length + 2);
                                    if (!href?.startsWith(`#${messageId}-`) || !labels.has(id)) {
                                        return <a href={href} {...props}>{children}</a>;
                                    }
                                    return <a href={href} aria-label={`Show evidence ${labels.get(id)}`}
                                        onClick={() => {
                                            const details = excerpts.current.get(id);
                                            if (details) details.open = true;
                                        }}>[{children}]</a>;
                                },
                            }}>
                                {citationText || '...'}
                            </ReactMarkdown>
                            {citations.map(citation => (
                                <details key={citation.id} id={`${messageId}-${citation.id}`}
                                    ref={node => {
                                        if (node) excerpts.current.set(citation.id, node);
                                        else excerpts.current.delete(citation.id);
                                    }}
                                    className="not-prose mt-2 rounded border border-gray-200 p-2 dark:border-gray-700">
                                    <summary className="cursor-pointer text-xs font-medium">
                                        [{labels.get(citation.id)}] {citation.title}
                                    </summary>
                                    <CitationCard citation={citation} />
                                </details>
                            ))}
                        </div>
                    ) : (
                        <div className="whitespace-pre-wrap font-medium text-[15px]">{message.content}</div>
                    )}
                </div>
            </div>
        </div>
    );
};

export default ChatMessage;
