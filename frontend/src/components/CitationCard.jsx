import React from 'react';

const CitationCard = ({ citation }) => (
    <div className="mt-2 space-y-2 text-sm">
        <p className="font-semibold">{citation.title}</p>
        {citation.evidence_type && <p className="text-xs capitalize">{citation.evidence_type}</p>}
        {citation.page && <p className="text-xs">Page {citation.page}</p>}
        <blockquote className="whitespace-pre-wrap border-l-2 border-indigo-500 pl-3">
            {citation.snippet}
        </blockquote>
        <div className="flex flex-wrap gap-3">
            {citation.pdf_url && (
                <a className="inline-flex rounded-md bg-indigo-600 px-3 py-1.5 font-medium text-white"
                    href={citation.pdf_url} target="_blank" rel="noopener noreferrer">
                    Open paper PDF
                </a>
            )}
            {citation.url && (
                <a className="inline-flex items-center text-indigo-600 dark:text-indigo-300 underline"
                    href={citation.url} target="_blank" rel="noopener noreferrer">
                    arXiv abstract
                </a>
            )}
            {!citation.pdf_url && (
                <p className="text-xs text-gray-600 dark:text-gray-300">
                    {citation.evidence_type === 'showcase note'
                        ? 'This is a demo note with no associated paper PDF.'
                        : 'The indexed excerpt is available here. The source PDF is unavailable.'}
                </p>
            )}
        </div>
    </div>
);

export default CitationCard;
