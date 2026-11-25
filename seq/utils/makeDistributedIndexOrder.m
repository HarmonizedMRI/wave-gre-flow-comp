function order = makeDistributedIndexOrder(idx, nInterleaves)
% makeDistributedIndexOrder  Reorder a sorted PE index list into interleaves.
%
%   order = makeDistributedIndexOrder(idx, nInterleaves) returns the entries
%   of idx as nInterleaves interleaves acquired one after another:
%   idx(1:n:end), idx(2:n:end), ..., idx(n:n:end) with n = nInterleaves.
%   Every interleave spans the whole index range, so each 1/nInterleaves of
%   the acquisition samples the full k-space extent along this axis instead
%   of one contiguous band. nInterleaves = 1 returns idx unchanged.
%
% Inputs:
%   idx          - Row vector of strictly increasing PE indices.
%   nInterleaves - Positive integer, at most numel(idx).
%
% Output:
%   order        - Row vector with the same entries as idx in acquisition
%                  order.

    if ~isvector(idx) || isempty(idx) || any(diff(idx) <= 0)
        error('idx must be a nonempty, strictly increasing vector.');
    end
    if ~isscalar(nInterleaves) || nInterleaves < 1 || ...
            nInterleaves ~= round(nInterleaves) || nInterleaves > numel(idx)
        error('nInterleaves must be an integer between 1 and numel(idx).');
    end

    idx = idx(:).';
    order = zeros(1, numel(idx));
    pos = 0;
    for s = 1:nInterleaves
        part = idx(s:nInterleaves:end);
        order(pos + (1:numel(part))) = part;
        pos = pos + numel(part);
    end
end
