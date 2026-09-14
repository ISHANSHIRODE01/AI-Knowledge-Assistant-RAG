import React from 'react';
import { BookOpen } from 'lucide-react';

const CitationCard = ({ citation }) => {
    return (
        <div className="flex items-start bg-gray-50 border border-gray-200 rounded-lg p-3 mt-2 shadow-sm">
            <BookOpen className="w-5 h-5 text-indigo-500 mt-1 mr-3 flex-shrink-0" />
            <div>
                <h4 className="text-sm font-semibold text-gray-800">{citation.title}</h4>
                <p className="text-xs text-gray-500">
                    Source: {citation.source} {citation.page ? `• Page ${citation.page}` : ''}
                </p>
            </div>
        </div>
    );
};

export default CitationCard;
