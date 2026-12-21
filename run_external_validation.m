function [predictions, metrics, nullR] = run_external_validation(dataDir, indexFile)
    % Use frozen predictions and the same permutations for all 12 model-target pairs.
    if nargin < 1 || isempty(dataDir)
        dataDir = pwd;
    end
    if nargin < 2
        indexFile = fullfile(dataDir, 'permutation_indices_2026.mat');
        if ~isfile(indexFile)
            indexFile = '';
        end
    end
    locked = load(fullfile(dataDir, 'locked.mat'), 'W', 'H', 'baseline', 'ids');
    external = load(fullfile(dataDir, 'external.mat'), 'X', 'C', 'ID');
    scoreFile = fullfile(dataDir, 'scores.csv');
    opts = detectImportOptions(scoreFile);
    opts = setvartype(opts, 'ID', 'string');
    observed = readtable(scoreFile, opts);
    id = external.ID(:);
    n = numel(id);
    assert(isequal(string(id), string(observed.ID(:))) && numel(unique(string(id))) == n, ...
           'Dataset 2 IDs must be unique and in the same order.');
    assert(isequal(size(external.C), [n 5]) && isequal(size(locked.H), [6 9]) && ...
           isequal(size(locked.baseline), [6 3]), 'Expected five covariates plus an intercept.');
    assert(isequal(size(external.X), [n 35778]) && ...
           isequal(locked.ids(:), find(triu(true(268), 1))), 'Check the FC dimensions and edge order.');
    assert(all(isfinite(external.X(:))) && all(isfinite(external.C(:))), ...
           'Dataset 2 inputs must be finite.');

    if isempty(indexFile)
        order = (1:n)';
        stream = RandStream('mt19937ar', 'Seed', 2026);
        indices = zeros(10000, n);
        for k = 1:10000
            indices(k, :) = randperm(stream, n);
        end
    else
        perm = load(indexFile);
        indices = double(perm.indices);
        order = (1:n)';
        if isfield(perm, 'ids')
            [found, order] = ismember(string(perm.ids(:)), string(id));
            assert(all(found) && numel(order) == n && numel(unique(order)) == n, ...
                   'Permutation and validation IDs must match one-to-one.');
        end
        assert(isequal(size(indices), [10000 n]) && all(sort(indices, 2) == (1:n), 'all'), ...
               'Provide 10000 permutations of the positions 1 through N.');
    end
    B = size(indices, 1);

    D = [ones(n, 1) double(external.C)];
    pred = double(external.X) * locked.W + D * locked.H;
    base = D * locked.baseline;
    targets = ["Fun_Seeking", "Reward_Responsivity", "Drive"];
    models = ["Elastic Net M1", "Traditional CPM", "Ridge", "CovOnly"];
    detail = cell(12, 1);
    summary = cell(12, 1);
    nullR = zeros(B, 12);
    for t = 1:3
        y = observed.(char(targets(t)));
        assert(all(isfinite(y)) && std(y) > 0, 'Expected finite, nonconstant validation scores.');
        byModel = [pred(:, 3 * t - 2:3 * t), base(:, t)];
        sst = sum((y - mean(y)).^2);
        % Only observed scores are shuffled.
        z = unit_centered(y(order));
        allR = [z.'; z(indices)] * unit_centered(byModel(order, :));
        for m = 1:4
            key = (t - 1) * 4 + m;
            yhat = byModel(:, m);
            err = yhat - y;
            [r, p] = corr(y, yhat, 'Type', 'Pearson');
            ci = tanh(atanh(r) + [-1, 1] * 1.959963984540054 / sqrt(n - 3));
            r2 = 1 - sum(err.^2) / sst;
            null = allR(2:end, m);
            nullR(:, key) = null;
            obs = allR(1, m);
            if isfinite(obs)
                pPerm = (1 + sum(abs(null) >= abs(obs))) / (B + 1);
            else
                pPerm = NaN;
            end
            limits = interp1(1:B, sort(null), 1 + (B - 1) * [.025, .975]);
            detail{key} = table(id, repmat(targets(t), n, 1), repmat(models(m), n, 1), y, yhat, err, ...
                                'VariableNames', {'ID', 'Target', 'Model', 'Observed', 'Predicted', 'Error'});
            summary{key} = table(targets(t), models(m), n, r, p, ci(1), ci(2), r2, ...
                                 sqrt(mean(err.^2)), mean(abs(err)), B, pPerm, mean(null), std(null), limits(1), limits(2), ...
                                 'VariableNames', {'Target', 'Model', 'N', 'Pearson_r', 'Pearson_p', 'CI_low', 'CI_high', ...
                                 'Predictive_R2', 'RMSE', 'MAE', 'NPermutations', 'Permutation_P', ...
                                 'Permutation_mean', 'Permutation_SD', 'Null_P025', 'Null_P975'});
        end
    end
    predictions = vertcat(detail{:});
    metrics = vertcat(summary{:});
end

function normalized = unit_centered(values)
    centered = values - mean(values, 1);
    normalized = centered ./ vecnorm(centered, 2, 1);
end
