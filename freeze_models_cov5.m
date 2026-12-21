function freeze_models_cov5(T, outputFile, dataDir)
    % Refit on all of Dataset 1. H holds the intercept and five covariate coefficients.
    if nargin < 3 || isempty(dataDir)
        dataDir = pwd;
    end
    if nargin < 2 || isempty(outputFile)
        outputFile = fullfile(dataDir, 'locked.mat');
    end
    if nargin < 1 || isempty(T)
        T = select_models(dataDir);
    end
    fc = load(fullfile(dataDir, 'rest_1_mats.mat'), 'rest_1_mats');
    scores = load(fullfile(dataDir, 'propertise.mat'), 'propertise');
    covars = load(fullfile(dataDir, 'control.mat'), 'control');
    Y = double(scores.propertise);
    N = size(Y, 1);
    assert(isequal(size(covars.control), [N 5]) && size(Y, 2) == 3, ...
           'Expected five covariates and three scores per participant.');
    assert(isequal(size(fc.rest_1_mats), [268 268 N]), 'Check Dataset 1 FC dimensions.');
    D = [ones(N, 1) double(covars.control)];
    Q = pinv(D);
    V = reshape(fc.rest_1_mats, [], N);
    ids = find(triu(true(268), 1));
    X = double(V(ids, :).');
    clear fc V;

    rng(2026, 'twister');
    fold = mod(randperm(N)' - 1, 10) + 1;
    W = zeros(numel(ids), 9);
    H = zeros(size(D, 2), 9);
    baseline = Q * Y;
    lambda = nan(9, 1);
    direction = zeros(size(W));
    screen = zeros(9, 1);
    stableMask = false(numel(ids), 3);
    targets = {'Fun_Seeking', 'Reward_Responsivity', 'Drive'};

    for t = 1:3
        y = Y(:, t);
        [r, p] = partialcorr(X, y, D(:, 2:end));
        for m = 1:3
            j = (t - 1) * 3 + m;
            ix = find(p <= T.PThreshold(j));
            F = X(:, ix);
            screen(j) = numel(ix);
            if isempty(ix)
                H(:, j) = baseline(:, t);
                continue
            elseif m == 1
                a = T.Alpha(j);
                [B, info] = lasso(F - D * (Q * F), y - D * (Q * y), 'Alpha', a);
                L = info.Lambda;
                sse = zeros(size(L));
                for k = 1:10
                    va = fold == k;
                    tr = ~va;
                    A = D * pinv(D(tr, :));
                    u = y - A * y(tr);
                    Z = F - A * F(tr, :);
                    [bk, fi] = lasso(Z(tr, :), u(tr), 'Alpha', a, 'Lambda', L);
                    sse = sse + sum((Z(va, :) * bk + fi.Intercept - u(va)).^2, 1);
                end
                [~, h] = min(sse);
                lambda(j) = L(h);
                b = B(:, h);
            elseif m == 2
                G = [r(ix) > 0 r(ix) < 0];
                co = pinv([D F * G]) * y;
                b = G * co(end - 1:end);
            else
                lambda(j) = T.Lambda(j);
                sd = std(F, 0, 1);
                sd(sd == 0) = 1;
                Z = (F - mean(F, 1)) ./ sd;
                U = Z - D * (Q * Z);
                b = (U' * ((U * U' + N * lambda(j) * eye(N)) \ (y - D * (Q * y)))) ./ sd';
            end
            W(ix, j) = b;
            H(:, j) = Q * (y - F * b);
            direction(ix, j) = sign(r(ix)) .* (b ~= 0);
        end

        % Stability describes the refitted elastic net. It does not filter validation features.
        folder = fullfile(dataDir, 'ENR_results', 'M1_cov', targets{t});
        freq = load(fullfile(folder, 'selection_frequency.mat'), 'frequency', 'edgeIds');
        assert(isequal(freq.edgeIds, ids), 'Inconsistent FC edge order.');
        stableMask(:, t) = W(:, 3 * t - 2) ~= 0 & freq.frequency(:) > .90;
    end
    trainMean = mean(Y);
    save(outputFile, 'W', 'H', 'lambda', 'direction', 'screen', 'baseline', 'trainMean', ...
         'ids', 'fold', 'stableMask', 'T');
end
