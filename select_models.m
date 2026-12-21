function T = select_models(dataDir)
    % Select models using Dataset 1 only. Higher pooled r wins, then lower MSE.
    if nargin < 1
        dataDir = pwd;
    end
    targets = {'Fun_Seeking', 'Reward_Responsivity', 'Drive'};
    methods = {'Elastic Net M1', 'Traditional CPM', 'Ridge'};
    rows = cell(9, 9);

    for t = 1:3
        target = targets{t};
        a = load(fullfile(dataDir, [target '.mat']), 'y', 'cpm', 'ridge', 'P', 'L');
        y = a.y;
        folder = fullfile(dataDir, 'ENR_results', 'M1_cov', target);
        en = load(fullfile(folder, 'selection_grid.mat'), 'grid', 'predictions', 'winner');
        V = {en.predictions, a.cpm, reshape(a.ridge, numel(y), [])};
        if t == 1
            pred = zeros(numel(y), 9);
        end

        for m = 1:3
            j = (t - 1) * 3 + m;
            r = corr(y, V{m});
            mse = mean((V{m} - y).^2, 1);
            alpha = NaN;
            lambda = NaN;
            if m == 1
                w = en.winner;
                P = en.grid.PThreshold(w);
                alpha = en.grid.Alpha(w);
            else
                valid = find(isfinite(r));
                if isempty(valid)
                    [~, w] = min(mse);
                else
                    ties = valid(r(valid) == max(r(valid)));
                    [~, idx] = min(mse(ties));
                    w = ties(idx);
                end
                if m == 2
                    P = a.P(w);
                else
                    [l, h] = ind2sub([numel(a.L), numel(a.P)], w);
                    P = a.P(h);
                    lambda = a.L(l);
                end
            end
            pred(:, j) = V{m}(:, w);
            e = pred(:, j) - y;
            r2 = 1 - sum(e.^2) / sum((y - mean(y)).^2);
            rows(j, :) = {target, methods{m}, r(w), sqrt(mse(w)), mean(abs(e)), r2, P, alpha, lambda};
        end
    end
    T = cell2table(rows, 'VariableNames', {'Target', 'Model', 'PearsonR', 'RMSE', 'MAE', ...
                                         'R2', 'PThreshold', 'Alpha', 'Lambda'});
    writetable(T, fullfile(dataDir, 'train_grid.csv'));
    save(fullfile(dataDir, 'selected.mat'), 'pred', 'T');
end
