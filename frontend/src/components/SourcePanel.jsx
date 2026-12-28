import React from 'react';
import CitationCard from './CitationCard';
import { BookOpen, AlertCircle } from 'lucide-react';

const SourcePanel = ({ citations }) => {
    return (
        <div className="w-72 lg:w-80 bg-white dark:bg-gray-800 border-l border-gray-200 dark:border-gray-700 flex flex-col h-full transition-colors flex-shrink-0">
            <div className="p-5 border-b border-gray-200 dark:border-gray-700 bg-gray-50/50 dark:bg-gray-900/50 transition-colors">
                <h2 className="text-sm font-bold text-gray-800 dark:text-gray-100 flex items-center tracking-wide uppercase">
                    <BookOpen className="w-4 h-4 mr-2 text-indigo-500" />
                    Sources
                </h2>
                <p className="text-xs text-gray-400 dark:text-gray-500 mt-1">Evidence cited in the latest answer</p>
            </div>
            
            <div className="flex-1 overflow-y-auto p-4 bg-gray-50 dark:bg-gray-900/20 transition-colors">
                {!citations || citations.length === 0 ? (
                    <div className="flex flex-col items-center justify-center p-6 text-center text-gray-400 dark:text-gray-500 mt-10 space-y-3">
                        <AlertCircle className="w-8 h-8 opacity-30" />
                        <p className="text-sm italic text-gray-500 dark:text-gray-400">
                            No passages cited.<br/>Ask a question to see references.
                        </p>
                    </div>
                ) : (
                    <div className="space-y-4">
                        {citations.map((citation, index) => (
                            <div key={citation.id} className="rounded-xl border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-800">
                                <span className="text-xs font-medium text-indigo-600 dark:text-indigo-300">
                                    [{index + 1}] {citation.id}
                                </span>
                                <CitationCard citation={citation} />
                            </div>
                        ))}
                    </div>
                )}
            </div>
        </div>
    );
};

export default SourcePanel;
