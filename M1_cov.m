function M1_cov(dataDir)
    % Elastic net with five unpenalized covariates and leave-one-out prediction.
    if nargin < 1
        dataDir = pwd;
    end
    targetNames = {'Fun_Seeking', 'Reward_Responsivity', 'Drive'};
    runName = 'M1_cov';
    seed = 2026;
    K = 10;
    alpha_num = [1 .9 .8 .7 .6 .5 .4 .3 .2 .1];
    p_value = [.05 .01 .005 .001 .0005 .0001];

    F = load(fullfile(dataDir, 'rest_1_mats.mat'), 'rest_1_mats');
    S = load(fullfile(dataDir, 'propertise.mat'), 'propertise');
    C = load(fullfile(dataDir, 'control.mat'), 'control');
    Y = double(S.propertise);
    control = double(C.control);
    N = size(Y, 1);
    nNode = 268;
    assert(size(Y, 2) == 3 && isequal(size(control), [N 5]), ...
           'Expected three scores and five covariates per participant.');
    assert(isequal(size(F.rest_1_mats), [nNode nNode N]), 'Check Dataset 1 FC dimensions.');
    edgeIds = find(triu(true(nNode), 1));
    v = reshape(F.rest_1_mats, [], N);
    X = double(v(edgeIds, :).');
    edgeOrder = 'MATLAB upper triangle (column major)';
    assert(all(isfinite(X(:))) && all(isfinite(Y(:))) && all(isfinite(control(:))), ...
           'Dataset 1 inputs must be finite.');
    clear F S C v;

    rng(seed, 'twister');
    inner_fold = zeros(N - 1, N);
    for i = 1:N
        inner_fold(:, i) = mod(randperm(N - 1)' - 1, K) + 1;
    end
    [A, T] = ndgrid(alpha_num, p_value);
    A = A(:);
    T = T(:);
    G = numel(A);
    for t = 1:size(Y, 2)
        y = Y(:, t);
        target = targetNames{t};
        folder = fullfile(dataDir, 'ENR_results', runName, target);
        if ~exist(folder, 'dir')
            mkdir(folder);
        end
        fprintf('\n%s | %s | N=%d | edges=%d\n', runName, target, N, size(X, 2));
        result = cell(N, 1);
        parfor i = 1:N
            train = (1:N)' ~= i;
            result{i} = outerFold(X(train, :), y(train), control(train, :), X(~train, :), control(~train, :), ...
                                  inner_fold(:, i), alpha_num, p_value);
        end

        % Select the screening threshold and alpha using pooled out-of-fold predictions.
        predictions = zeros(N, G);
        allLambda = zeros(N, G);
        allMSE = zeros(N, G);
        for i = 1:N
            predictions(i, :) = result{i}.pred;
            allLambda(i, :) = result{i}.lambda;
            allMSE(i, :) = result{i}.mse;
        end
        rGrid = columnR(y, predictions).';
        mseGrid = mean((predictions - y).^2, 1).';
        winner = pickR(rGrid, mseGrid);
        choice = repmat(winner, N, 1);
        pre_score = predictions(:, winner);
        lambda = allLambda(:, winner);
        innerMSE = allMSE(:, winner);
        nScreen = zeros(N, 1);
        nNonzero = zeros(N, 1);
        intercept = zeros(N, 1);
        models = cell(N, 1);
        covBeta = zeros(N, size(control, 2));
        for i = 1:N
            z = result{i};
            nScreen(i) = z.screen(winner);
            models{i} = z.models{winner};
            nNonzero(i) = numel(models{i}.beta);
            intercept(i) = z.b0(winner);
            covBeta(i, :) = z.cb(:, winner)';
        end
        grid = table(A, T, rGrid, sqrt(mseGrid), mean(abs(predictions - y), 1).', ...
                     1 - N * mseGrid / sum((y - mean(y)).^2), (1:G)' == winner, ...
                     'VariableNames', {'Alpha', 'PThreshold', 'PearsonR', 'RMSE', 'MAE', 'R2', 'Selected'});
        writetable(grid, fullfile(folder, 'selection_grid.csv'));
        save(fullfile(folder, 'selection_grid.mat'), 'grid', 'predictions', 'allLambda', 'allMSE', 'winner');

        trainMean = (sum(y) - y) / (N - 1);
        err = pre_score - y;
        baselineRMSE = sqrt(mean((trainMean - y).^2));
        R2 = 1 - sum(err.^2) / sum((y - mean(y)).^2);
        R2vsTrainMean = 1 - sum(err.^2) / sum((y - trainMean).^2);
        covOnly = nNonzero == 0;
        summary = table({target}, {runName}, N, corr(pre_score, y), sqrt(mean(err.^2)), ...
                        mean(abs(err)), R2, baselineRMSE, R2vsTrainMean, std(y), std(pre_score), ...
                        std(pre_score) / std(y), sum(covOnly), sum(nScreen == 0), ...
                        'VariableNames', {'Target', 'Model', 'N', 'PearsonR', 'RMSE', 'MAE', 'R2', ...
                             'MeanBaselineRMSE', 'R2vsTrainMean', 'ObservedSD', 'PredictedSD', ...
                             'SDRatio', 'CovariatesOnlyFolds', 'EmptyScreenFolds'});
        fold_result = table((1:N)', y, pre_score, trainMean, err, A(choice), T(choice), ...
                            lambda, innerMSE, nScreen, nNonzero, covOnly, intercept, ...
                            'VariableNames', {'SubjectRow', 'Observed', 'Predicted', 'TrainMean', 'Error', 'Alpha', ...
                             'PThreshold', 'Lambda', 'InnerMSE', 'NScreened', 'NNonzero', ...
                             'CovariatesOnly', 'Intercept'});

        % Fold directions refer to partial correlations, not fitted coefficients.
        nEdges = size(X, 2);
        count = zeros(1, nEdges);
        pos_count = zeros(1, nEdges);
        neg_count = zeros(1, nEdges);
        edgeIndex = cell(N, 1);
        edgeBeta = cell(N, 1);
        edgeDirection = cell(N, 1);
        for i = 1:N
            model = models{i};
            idx = model.index;
            edgeIndex{i} = idx;
            edgeBeta{i} = model.beta;
            edgeDirection{i} = model.direction;
            if isempty(idx)
                continue
            end
            count(idx) = count(idx) + 1;
            pos_count(idx) = pos_count(idx) + double(model.direction(:).' > 0);
            neg_count(idx) = neg_count(idx) + double(model.direction(:).' < 0);
        end
        frequency = count / N;
        writetable(summary, fullfile(folder, 'summary.csv'));
        writetable(fold_result, fullfile(folder, 'fold_result.csv'));
        save(fullfile(folder, 'fold_result.mat'), 'fold_result', 'summary', 'inner_fold', ...
             'seed', 'K', 'alpha_num', 'p_value', 'runName', 'target', 'edgeOrder', ...
             'nNode', 'edgeIndex', 'edgeBeta', 'edgeDirection', 'intercept', 'covBeta', 'choice');
        save(fullfile(folder, 'pre_score.mat'), 'pre_score');
        save(fullfile(folder, 'selection_frequency.mat'), 'frequency', 'edgeIds', 'pos_count', 'neg_count');
    end
end

function z = outerFold(x, y, c, xt, ct, fold, alpha, pGrid)
    % Screen within the outer training set. Inner folds select lambda.
    [r, p] = partialcorr(x, y, c);
    G = numel(alpha) * numel(pGrid);
    z.pred = zeros(1, G);
    z.lambda = nan(1, G);
    z.mse = zeros(1, G);
    z.screen = zeros(1, G);
    z.b0 = zeros(1, G);
    z.models = cell(1, G);
    D = [ones(size(c, 1), 1) c];
    Dt = [1 ct];
    Q = pinv(D);
    z.cb = zeros(size(c, 2), G);
    for ip = 1:numel(pGrid)
        mask = find(p <= pGrid(ip));
        F = x(:, mask);
        yr = y - D * (Q * y);
        Fr = F - D * (Q * F);
        FY = cell(max(fold), 1);
        FX = cell(max(fold), 1);
        for k = 1:max(fold)
            tr = fold ~= k;
            H = D * pinv(D(tr, :));
            FY{k} = y - H * y(tr);
            FX{k} = F - H * F(tr, :);
        end
        for ia = 1:numel(alpha)
            g = ia + (ip - 1) * numel(alpha);
            z.screen(g) = numel(mask);
            if isempty(mask)
                b = zeros(0, 1);
                e = zeros(size(y));
                for k = 1:max(fold)
                    va = fold == k;
                    e(va) = FY{k}(va);
                end
                z.mse(g) = mean(e.^2);
            else
                [B, info] = lasso(Fr, yr, 'Alpha', alpha(ia));
                path = info.Lambda;
                sse = zeros(size(path));
                for k = 1:max(fold)
                    va = fold == k;
                    tr = ~va;
                    [bk, fi] = lasso(FX{k}(tr, :), FY{k}(tr), 'Alpha', alpha(ia), 'Lambda', path);
                    delta = FX{k}(va, :) * bk + fi.Intercept - FY{k}(va);
                    sse = sse + sum(delta.^2, 1);
                end
                [z.mse(g), j] = min(sse / numel(y));
                b = B(:, j);
                z.lambda(g) = path(j);
            end
            coef = Q * (y - F * b);
            z.pred(g) = Dt * coef + xt(:, mask) * b;
            z.b0(g) = coef(1);
            z.cb(:, g) = coef(2:end);
            z.models{g} = packModel(mask, b, r);
        end
    end
end

function m = packModel(mask, b, r)
    take = b ~= 0;
    m.index = mask(take);
    m.beta = b(take);
    m.direction = sign(r(m.index));
end

function q = columnR(y, pred)
    yc = y - mean(y);
    pc = pred - mean(pred, 1);
    q = (yc.' * pc) ./ sqrt(sum(yc.^2) * sum(pc.^2, 1));
    q(max(pred, [], 1) == min(pred, [], 1)) = NaN;
end

function j = pickR(r, mse)
    ok = find(isfinite(r));
    if isempty(ok)
        [~, j] = min(mse);
    else
        tied = ok(r(ok) == max(r(ok)));
        [~, q] = min(mse(tied));
        j = tied(q);
    end
end
